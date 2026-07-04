import json
import pennylane as qp
import pennylane.numpy as np

dev = qp.device('default.qubit', wires=['atom', 'cat'])

@qp.qnode(dev)
def evolve_atom_cat(unitary, params):
    """
    Circuit that implements the evolution of the atom-cat system under the action of a unitary
    and the change of basis in the atom wire before measuring.

    Args:
        unitary (np.array(complex)): The matrix of a 4x4 unitary operator.
        params (list(float)): A list of three angles corresponding to the parameters
        of the U3 gate

    Returns:
        (np.tensor): The state of the joint atom-cat system after unitary evolution.
    """

    qp.QubitUnitary(unitary, wires=['atom', 'cat'])
    qp.U3(*params, wires='atom')

    return qp.state()


def u3_parameters(unitary):
    """
    Find adequate parameters that yield a uniform position on the cat wire
    when the atom wire is measured to be |0>.

    Args:
        unitary (np.array(complex)): The matrix of a 4x4 unitary operator.

    Returns:
        (np.array(float)): The parameters for the U3 change of basis that yield
        a uniform superposition for the cat when the atom is measured in the
        state |0>.
    """

    U = np.array(unitary, dtype=complex)

    # First column of U = U|00>, split into atom-branches
    c00, c01, c10, c11 = U[0, 0], U[1, 0], U[2, 0], U[3, 0]

    w0 = np.array([c00, c01])  # cat-branch when atom = 0
    w1 = np.array([c10, c11])  # cat-branch when atom = 1

    A = w0[0] - w0[1]
    B = w1[0] - w1[1]

    if abs(B) < 1e-12:
        # branch 1 doesn't distinguish cat states; just need cos(theta/2)*A = 0
        theta = np.pi if abs(A) > 1e-12 else 0.0
        delta = 0.0
    else:
        z = A / B
        theta = 2 * np.arctan(abs(z))
        delta = np.angle(z)

    phi = 0.0

    return np.array([theta, phi, delta])


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:

    ins = json.loads(test_case_input)
    output = u3_parameters(ins).tolist()

    if np.isclose(evolve_atom_cat(ins, output)[0], evolve_atom_cat(ins, output)[1], atol=5e-2):

        return "Cat state generated"

    return "Cat state not generated"


def check(solution_output: str, expected_output: str) -> None:

    def unitary_circ():
        qp.Hadamard(wires=0)
        qp.CNOT(wires=[0, 1])

    U1 = qp.matrix(unitary_circ, wire_order=[0, 1])()

    assert np.isclose(evolve_atom_cat(U1, [1, 1, 1])[0], 0.62054458), "Your evolve_atom_cat circuit does not do what is expected."
    assert solution_output == expected_output, "Your parameters do not generate a Schrodinger cat"


# These are the public test cases
test_cases = [
    ('[[ 0.70710678,  0 ,  0.70710678,  0], [0 ,0.70710678, 0, 0.70710678], [ 0,  0.70710678,  0, -0.70710678], [ 0.70710678,  0, -0.70710678,  0]]', 'Cat state generated'),
    ('[[-0.00202114,  0.99211964, -0.05149589, -0.11420469], [-0.13637119, -0.1236727 , -0.30532593, -0.93428263], [0.89775373,  0.00794205, -0.363445  ,  0.24876274], [ 0.41885207, -0.01845563, -0.8786535 ,  0.22845207]]', 'Cat state generated')
]

# This will run the public test cases locally
for i, (input_, expected_output) in enumerate(test_cases):
    print(f"Running test case {i} with input '{input_}'...")

    try:
        output = run(input_)

    except Exception as exc:
        print(f"Runtime Error. {exc}")

    else:
        try:
            check(output, expected_output)
            print("Correct!")
        except AssertionError as msg:
            print(f"Wrong Answer. Have: '{output}'. Want: '{expected_output}'. ({msg})")
