import argparse
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, Executor
from qiskit_ibm_runtime.quantum_program import QuantumProgram


def _gen_rep_code(d: int, r: int) -> QuantumCircuit:
    """Build bit flip repetition code circuit: odd distance d (= data qubits) and r rounds."""
    if d < 3 or d % 2 == 0:
        raise ValueError(f"Code distance d must be an odd integer >= 3, got {d}")
    if r < 1:
        raise ValueError(f"Rounds r must be >= 1, got {r}")

    data = QuantumRegister(d, "data")
    ancillae = QuantumRegister(d - 1, "anc")
    readout = ClassicalRegister(d, "readout")
    syndromes = [ClassicalRegister(d - 1, f"syn_{rnd}") for rnd in range(r)]

    qc = QuantumCircuit(data, ancillae, *syndromes, readout)

    for rnd in range(r):
        # Stabilizers
        for i in range(d - 1):
            qc.cx(data[i], ancillae[i])
        for i in range(d - 1):
            qc.cx(data[i + 1], ancillae[i])

        qc.barrier()
        qc.measure(ancillae, syndromes[rnd])
        qc.barrier(label="meas_dd")  # Marks the end of the readout idle window
        qc.reset(ancillae)

    qc.measure(data, readout)
    return qc


def _get_backend(min_qubits: int):
    service = QiskitRuntimeService()
    return service.least_busy(
        operational=True,
        simulator=False,
        min_num_qubits=min_qubits,
        filters=lambda b: "reset" in b.operation_names,
    )


def _sample_memory(isa, backend, shots):
    program = QuantumProgram(
        shots=shots,
        meas_level="both",
    )
    program.append_circuit_item(isa)
    executor = Executor(backend)
    job = executor.run(program)
    print(f"Submitted to {backend.name}, job_id={job.job_id()}")
    return job.result()


def _get_noise(d: int, r: int, shots: int):
    """Sample bit-flip (Z-basis) repetition-code shots for odd distance d and r rounds."""
    if shots < 1:
        raise ValueError(f"Shots must be >= 1, got {shots}")
    rc = _gen_rep_code(d, r)
    backend = _get_backend(min_qubits=2 * d - 1)
    isa = transpile(rc, backend=backend, optimization_level=3)
    if isa.count_ops().get("swap", 0):
        print("Warning: transpiled circuit contains SWAPs:", isa.count_ops()["swap"])
    print("Initial physical qubits:", isa.layout.initial_index_layout(filter_ancillas=True))
    return _sample_memory(isa, backend, shots)


def _parse_args():
    p = argparse.ArgumentParser(description="Sample repetition-code bits + IQ data on an IBM QPU.")
    p.add_argument("-d", "--d", type=int, default=3, help="Odd code distance >= 3 (default: 3)")
    p.add_argument("-r", "--r", type=int, default=3, help="Syndrome rounds >= 1 (default: 3)")
    p.add_argument("-s", "--shots", type=int, default=32, help="Number of shots (default: 32)")
    p.add_argument("-o", "--out", type=Path, default=None, help="Output .npz path (default: data/rep_d{d}_r{r}.npz)")
    return p.parse_args()


def main():
    args = _parse_args()
    path = args.out or Path(f"data/rep_d{args.d}_r{args.r}.npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    result = _get_noise(args.d, args.r, args.shots)
    item = result[0]
    np.savez(path, **item)
    print(f"Saved {list(item.keys())} to {path}")


if __name__ == "__main__":
    main()
