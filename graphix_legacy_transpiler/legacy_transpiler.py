"""Gate-to-MBQC transpiler as originally implemented in Graphix.

accepts desired gate operations and transpile into MBQC measurement patterns.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

# assert_never introduced in Python 3.11
# override introduced in Python 3.12
from typing_extensions import assert_never

from graphix import command, instruction
from graphix.command import E, M, N, X, Z
from graphix.fundamentals import ANGLE_PI, Axis
from graphix.instruction import InstructionKind
from graphix.measurements import Measurement, PauliMeasurement
from graphix.pattern import Pattern
from graphix.transpiler import Circuit, TranspileResult

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from graphix.command import CommandType
    from graphix.fundamentals import ParameterizedAngle
    from graphix.instruction import InstructionType, InstructionTypeWithoutRZZ


def _check_target(out: Sequence[int | None], index: int) -> int:
    target = out[index]
    if target is None:
        msg = f"Qubit {index} has already been measured."
        raise ValueError(msg)
    return target


def transpile(circuit: Circuit) -> TranspileResult:
    """Transpile the circuit to a pattern.

    Returns
    -------
    result : :class:`TranspileResult` object
    """
    n_node = circuit.width
    out: list[int | None] = list(range(circuit.width))
    pattern = Pattern(input_nodes=list(range(circuit.width)))
    classical_outputs = []
    for instr in _transpile_rzz(circuit.instruction):
        match instr.kind:
            case instruction.InstructionKind.CZ:
                target0 = _check_target(out, instr.targets[0])
                target1 = _check_target(out, instr.targets[1])
                seq = _cz_command(target0, target1)
                pattern.extend(seq)
            case instruction.InstructionKind.CNOT:
                ancilla = [n_node, n_node + 1]
                control = _check_target(out, instr.control)
                target = _check_target(out, instr.target)
                out[instr.control], out[instr.target], seq = _cnot_command(
                    control, target, ancilla
                )
                pattern.extend(seq)
                n_node += 2
            case instruction.InstructionKind.SWAP:
                target0 = _check_target(out, instr.targets[0])
                target1 = _check_target(out, instr.targets[1])
                out[instr.targets[0]], out[instr.targets[1]] = (
                    target1,
                    target0,
                )
            case instruction.InstructionKind.I:
                pass
            case instruction.InstructionKind.H:
                single_ancilla = n_node
                target = _check_target(out, instr.target)
                out[instr.target], seq = _h_command(target, single_ancilla)
                pattern.extend(seq)
                n_node += 1
            case instruction.InstructionKind.S:
                ancilla = [n_node, n_node + 1]
                target = _check_target(out, instr.target)
                out[instr.target], seq = _s_command(target, ancilla)
                pattern.extend(seq)
                n_node += 2
            case instruction.InstructionKind.X:
                ancilla = [n_node, n_node + 1]
                target = _check_target(out, instr.target)
                out[instr.target], seq = _x_command(target, ancilla)
                pattern.extend(seq)
                n_node += 2
            case instruction.InstructionKind.Y:
                ancilla = [n_node, n_node + 1, n_node + 2, n_node + 3]
                target = _check_target(out, instr.target)
                out[instr.target], seq = _y_command(target, ancilla)
                pattern.extend(seq)
                n_node += 4
            case instruction.InstructionKind.Z:
                ancilla = [n_node, n_node + 1]
                target = _check_target(out, instr.target)
                out[instr.target], seq = _z_command(target, ancilla)
                pattern.extend(seq)
                n_node += 2
            case instruction.InstructionKind.RX:
                ancilla = [n_node, n_node + 1]
                target = _check_target(out, instr.target)
                out[instr.target], seq = _rx_command(target, ancilla, instr.angle)
                pattern.extend(seq)
                n_node += 2
            case instruction.InstructionKind.RY:
                ancilla = [n_node, n_node + 1, n_node + 2, n_node + 3]
                target = _check_target(out, instr.target)
                out[instr.target], seq = _ry_command(target, ancilla, instr.angle)
                pattern.extend(seq)
                n_node += 4
            case instruction.InstructionKind.RZ:
                ancilla = [n_node, n_node + 1]
                target = _check_target(out, instr.target)
                out[instr.target], seq = _rz_command(target, ancilla, instr.angle)
                pattern.extend(seq)
                n_node += 2
            case instruction.InstructionKind.CCX:
                ancilla = [n_node + i for i in range(18)]
                control0 = _check_target(out, instr.controls[0])
                control1 = _check_target(out, instr.controls[1])
                target = _check_target(out, instr.target)
                (
                    out[instr.controls[0]],
                    out[instr.controls[1]],
                    out[instr.target],
                    seq,
                ) = _ccx_command(
                    control0,
                    control1,
                    target,
                    ancilla,
                )
                pattern.extend(seq)
                n_node += 18
            case instruction.InstructionKind.M:
                target = _check_target(out, instr.target)
                seq = _m_command(target, instr.axis)
                pattern.extend(seq)
                classical_outputs.append(target)
                out[instr.target] = None
            case _:
                assert_never(instr.kind)
    output_nodes = [node for node in out if node is not None]
    pattern.reorder_output_nodes(output_nodes)
    return TranspileResult(pattern, tuple(classical_outputs))


def _cnot_command(
    control_node: int, target_node: int, ancilla: Sequence[int]
) -> tuple[int, int, list[command.CommandType]]:
    """MBQC commands for CNOT gate.

    Parameters
    ----------
    control_node : int
        control node on graph
    target : int
        target node on graph
    ancilla : list of two ints
        ancilla node indices to be added to graph

    Returns
    -------
    control_out : int
        control node on graph after the gate
    target_out : int
        target node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 2
    seq: list[CommandType] = [N(node=ancilla[0]), N(node=ancilla[1])]
    seq.extend(
        (
            E(nodes=(target_node, ancilla[0])),
            E(nodes=(control_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            M(node=target_node),
            M(node=ancilla[0], s_domain={target_node}),
            X(node=ancilla[1], domain={ancilla[0]}),
            Z(node=ancilla[1], domain={target_node}),
            Z(node=control_node, domain={target_node}),
        )
    )
    return control_node, ancilla[1], seq


def _cz_command(target_1: int, target_2: int) -> list[CommandType]:
    """MBQC commands for CZ gate.

    Parameters
    ----------
    target_1 : int
        target node on graph
    target_2 : int
        other target node on graph

    Returns
    -------
    commands : list
        list of MBQC commands
    """
    return [E(nodes=(target_1, target_2))]


def _m_command(input_node: int, axis: Axis) -> list[CommandType]:
    """MBQC commands for measuring qubit.

    Parameters
    ----------
    input_node : int
        target node on graph
    axis : Axis
        measurement basis

    Returns
    -------
    commands : list
        list of MBQC commands
    """
    # `measurement.angle` and `M.angle` are both expressed in units of π.
    return [M(input_node, PauliMeasurement(axis))]


def _h_command(input_node: int, ancilla: int) -> tuple[int, list[CommandType]]:
    """MBQC commands for Hadamard gate.

    Parameters
    ----------
    input_node : int
        target node on graph
    ancilla : int
        ancilla node index to be added

    Returns
    -------
    out_node : int
        control node on graph after the gate
    commands : list
        list of MBQC commands
    """
    seq: list[CommandType] = [N(node=ancilla)]
    seq.extend(
        (
            E(nodes=(input_node, ancilla)),
            M(node=input_node),
            X(node=ancilla, domain={input_node}),
        )
    )
    return ancilla, seq


def _s_command(
    input_node: int, ancilla: Sequence[int]
) -> tuple[int, list[command.CommandType]]:
    """MBQC commands for S gate.

    Parameters
    ----------
    input_node : int
        input node index
    ancilla : list of two ints
        ancilla node indices to be added to graph

    Returns
    -------
    out_node : int
        control node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 2
    seq: list[CommandType] = [N(node=ancilla[0]), command.N(node=ancilla[1])]
    seq.extend(
        (
            E(nodes=(input_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            M(input_node, -Measurement.Y),
            M(node=ancilla[0], s_domain={input_node}),
            X(node=ancilla[1], domain={ancilla[0]}),
            Z(node=ancilla[1], domain={input_node}),
        )
    )
    return ancilla[1], seq


def _x_command(
    input_node: int, ancilla: Sequence[int]
) -> tuple[int, list[command.CommandType]]:
    """MBQC commands for Pauli X gate.

    Parameters
    ----------
    input_node : int
        input node index
    ancilla : list of two ints
        ancilla node indices to be added to graph

    Returns
    -------
    out_node : int
        control node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 2
    seq: list[CommandType] = [N(node=ancilla[0]), N(node=ancilla[1])]
    seq.extend(
        (
            E(nodes=(input_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            M(node=input_node),
            M(ancilla[0], -Measurement.X, s_domain={input_node}),
            X(node=ancilla[1], domain={ancilla[0]}),
            Z(node=ancilla[1], domain={input_node}),
        )
    )
    return ancilla[1], seq


def _y_command(
    input_node: int, ancilla: Sequence[int]
) -> tuple[int, list[command.CommandType]]:
    """MBQC commands for Pauli Y gate.

    Parameters
    ----------
    input_node : int
        input node index
    ancilla : list of four ints
        ancilla node indices to be added to graph

    Returns
    -------
    out_node : int
        control node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 4
    seq: list[CommandType] = [N(node=ancilla[0]), N(node=ancilla[1])]
    seq.extend([N(node=ancilla[2]), N(node=ancilla[3])])
    seq.extend(
        (
            E(nodes=(input_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            E(nodes=(ancilla[1], ancilla[2])),
            E(nodes=(ancilla[2], ancilla[3])),
            M(input_node, Measurement.Y),
            M(ancilla[0], -Measurement.X, s_domain={input_node}),
            M(ancilla[1], -Measurement.Y, s_domain={ancilla[0]}, t_domain={input_node}),
            M(node=ancilla[2], s_domain={ancilla[1]}, t_domain={ancilla[0]}),
            X(node=ancilla[3], domain={ancilla[2]}),
            Z(node=ancilla[3], domain={ancilla[1]}),
        )
    )
    return ancilla[3], seq


def _z_command(
    input_node: int, ancilla: Sequence[int]
) -> tuple[int, list[command.CommandType]]:
    """MBQC commands for Pauli Z gate.

    Parameters
    ----------
    input_node : int
        input node index
    ancilla : list of two ints
        ancilla node indices to be added to graph

    Returns
    -------
    out_node : int
        control node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 2
    seq: list[CommandType] = [N(node=ancilla[0]), N(node=ancilla[1])]
    seq.extend(
        (
            E(nodes=(input_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            M(input_node, -Measurement.X),
            M(node=ancilla[0], s_domain={input_node}),
            X(node=ancilla[1], domain={ancilla[0]}),
            Z(node=ancilla[1], domain={input_node}),
        )
    )
    return ancilla[1], seq


def _rx_command(
    input_node: int, ancilla: Sequence[int], angle: ParameterizedAngle
) -> tuple[int, list[command.CommandType]]:
    """MBQC commands for X rotation gate.

    Parameters
    ----------
    input_node : int
        input node index
    ancilla : list of two ints
        ancilla node indices to be added to graph
    angle : ParameterizedAngle
        measurement angle in units of π

    Returns
    -------
    out_node : int
        control node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 2
    seq: list[CommandType] = [N(node=ancilla[0]), N(node=ancilla[1])]
    seq.extend(
        (
            E(nodes=(input_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            M(node=input_node),
            M(ancilla[0], Measurement.XY(-angle), s_domain={input_node}),
            X(node=ancilla[1], domain={ancilla[0]}),
            Z(node=ancilla[1], domain={input_node}),
        )
    )
    return ancilla[1], seq


def _ry_command(
    input_node: int, ancilla: Sequence[int], angle: ParameterizedAngle
) -> tuple[int, list[command.CommandType]]:
    """MBQC commands for Y rotation gate.

    Parameters
    ----------
    input_node : int
        input node index
    ancilla : list of four ints
        ancilla node indices to be added to graph
    angle : ParameterizedAngle
        rotation angle in units of π

    Returns
    -------
    out_node : int
        control node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 4
    seq: list[CommandType] = [N(node=ancilla[0]), N(node=ancilla[1])]
    seq.extend([N(node=ancilla[2]), N(node=ancilla[3])])
    seq.extend(
        (
            E(nodes=(input_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            E(nodes=(ancilla[1], ancilla[2])),
            E(nodes=(ancilla[2], ancilla[3])),
            M(input_node, Measurement.Y),
            M(ancilla[0], Measurement.XY(-angle), s_domain={input_node}),
            M(ancilla[1], -Measurement.Y, s_domain={ancilla[0]}, t_domain={input_node}),
            M(node=ancilla[2], s_domain={ancilla[1]}, t_domain={ancilla[0]}),
            X(node=ancilla[3], domain={ancilla[2]}),
            Z(node=ancilla[3], domain={ancilla[1]}),
        )
    )
    return ancilla[3], seq


def _rz_command(
    input_node: int, ancilla: Sequence[int], angle: ParameterizedAngle
) -> tuple[int, list[command.CommandType]]:
    """MBQC commands for Z rotation gate.

    Parameters
    ----------
    input_node : int
        input node index
    ancilla : list of two ints
        ancilla node indices to be added to graph
    angle : ParameterizedAngle
        measurement angle in units of π

    Returns
    -------
    out_node : int
        node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 2
    seq: list[CommandType] = [
        N(node=ancilla[0]),
        N(node=ancilla[1]),
    ]  # assign new qubit labels
    seq.extend(
        (
            E(nodes=(input_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            M(input_node, Measurement.XY(-angle)),
            M(node=ancilla[0], s_domain={input_node}),
            X(node=ancilla[1], domain={ancilla[0]}),
            Z(node=ancilla[1], domain={input_node}),
        )
    )
    return ancilla[1], seq


def _ccx_command(
    control_node1: int,
    control_node2: int,
    target_node: int,
    ancilla: Sequence[int],
) -> tuple[int, int, int, list[command.CommandType]]:
    """MBQC commands for CCX gate.

    Parameters
    ----------
    control_node1 : int
        first control node on graph
    control_node2 : int
        second control node on graph
    target_node : int
        target node on graph
    ancilla : list of int
        ancilla node indices to be added to graph

    Returns
    -------
    control_out1 : int
        first control node on graph after the gate
    control_out2 : int
        second control node on graph after the gate
    target_out : int
        target node on graph after the gate
    commands : list
        list of MBQC commands
    """
    assert len(ancilla) == 18
    seq: list[CommandType] = [
        N(node=ancilla[i]) for i in range(18)
    ]  # assign new qubit labels
    seq.extend(
        (
            E(nodes=(target_node, ancilla[0])),
            E(nodes=(ancilla[0], ancilla[1])),
            E(nodes=(ancilla[1], ancilla[2])),
            E(nodes=(ancilla[1], control_node2)),
            E(nodes=(control_node1, ancilla[14])),
            E(nodes=(ancilla[2], ancilla[3])),
            E(nodes=(ancilla[14], ancilla[4])),
            E(nodes=(ancilla[3], ancilla[5])),
            E(nodes=(ancilla[3], ancilla[4])),
            E(nodes=(ancilla[5], ancilla[6])),
            E(nodes=(control_node2, ancilla[6])),
            E(nodes=(control_node2, ancilla[9])),
            E(nodes=(ancilla[6], ancilla[7])),
            E(nodes=(ancilla[9], ancilla[4])),
            E(nodes=(ancilla[9], ancilla[10])),
            E(nodes=(ancilla[7], ancilla[8])),
            E(nodes=(ancilla[10], ancilla[11])),
            E(nodes=(ancilla[4], ancilla[8])),
            E(nodes=(ancilla[4], ancilla[11])),
            E(nodes=(ancilla[4], ancilla[16])),
            E(nodes=(ancilla[8], ancilla[12])),
            E(nodes=(ancilla[11], ancilla[15])),
            E(nodes=(ancilla[12], ancilla[13])),
            E(nodes=(ancilla[16], ancilla[17])),
            M(node=target_node),
            M(node=ancilla[0], s_domain={target_node}),
            M(node=ancilla[1], s_domain={ancilla[0]}, t_domain={target_node}),
            M(node=control_node1),
            M(
                ancilla[2],
                Measurement.XY(-7 * ANGLE_PI / 4),
                s_domain={ancilla[1]},
                t_domain={ancilla[0]},
            ),
            M(node=ancilla[14], s_domain={control_node1}),
            M(
                node=ancilla[3],
                s_domain={ancilla[2]},
                t_domain={ancilla[1], ancilla[14]},
            ),
            M(
                ancilla[5],
                Measurement.XY(-ANGLE_PI / 4),
                s_domain={ancilla[3]},
                t_domain={ancilla[2]},
            ),
            M(
                control_node2,
                Measurement.XY(-ANGLE_PI / 4),
                t_domain={ancilla[5], ancilla[0]},
            ),
            M(node=ancilla[6], s_domain={ancilla[5]}, t_domain={ancilla[3]}),
            M(node=ancilla[9], s_domain={control_node2}, t_domain={ancilla[14]}),
            M(
                ancilla[7],
                Measurement.XY(-7 * ANGLE_PI / 4),
                s_domain={ancilla[6]},
                t_domain={ancilla[5]},
            ),
            M(
                ancilla[10],
                Measurement.XY(-7 * ANGLE_PI / 4),
                s_domain={ancilla[9]},
                t_domain={control_node2},
            ),
            M(
                ancilla[4],
                Measurement.XY(-ANGLE_PI / 4),
                s_domain={ancilla[14]},
                t_domain={
                    control_node1,
                    control_node2,
                    ancilla[2],
                    ancilla[7],
                    ancilla[10],
                },
            ),
            M(
                node=ancilla[8],
                s_domain={ancilla[7]},
                t_domain={ancilla[14], ancilla[6]},
            ),
            M(
                node=ancilla[11],
                s_domain={ancilla[10]},
                t_domain={ancilla[9], ancilla[14]},
            ),
            M(
                ancilla[12],
                Measurement.XY(-ANGLE_PI / 4),
                s_domain={ancilla[8]},
                t_domain={ancilla[7]},
            ),
            M(
                node=ancilla[16],
                s_domain={ancilla[4]},
                t_domain={ancilla[14]},
            ),
            X(node=ancilla[17], domain={ancilla[16]}),
            X(node=ancilla[15], domain={ancilla[11]}),
            X(node=ancilla[13], domain={ancilla[12]}),
            Z(node=ancilla[17], domain={ancilla[4]}),
            Z(node=ancilla[15], domain={ancilla[10]}),
            Z(node=ancilla[13], domain={ancilla[8]}),
        )
    )
    return ancilla[17], ancilla[15], ancilla[13], seq


def _transpile_rzz(
    instructions: Iterable[InstructionType],
) -> Iterator[InstructionTypeWithoutRZZ]:
    for instr in instructions:
        if instr.kind == InstructionKind.RZZ:
            yield instruction.CNOT(control=instr.control, target=instr.target)
            yield instruction.RZ(target=instr.target, angle=instr.angle)
            yield instruction.CNOT(control=instr.control, target=instr.target)
        else:
            yield instr
