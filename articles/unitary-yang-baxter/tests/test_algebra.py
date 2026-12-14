"""Small regression tests. Run at the project root by unittest discovery."""
import unittest
import sympy as s
from symbolic_computations import yb as y, deformations as jets, recognition as rec
from symbolic_computations import even


class ExactTensorTests(unittest.TestCase):
    def same(self,A,B):
        self.assertTrue(y.exact_zero(A-B))

    def test_braid_and_nonexample(self):
        for R in (y.flip(2), y.bell(), y.example(), y.example(1,1,twist=True)):
            self.assertTrue(y.verify(R))
        self.assertFalse(y.verify(y.tensor(y.X,y.Z)))
        self.assertFalse(y.verify(2*y.flip(2)))
        with self.assertRaises(ValueError): y.dim(s.eye(5))
        with self.assertRaises(IndexError): y.braid(y.flip(2),3,[0])

    def test_qutrit(self):
        R=y.example()
        self.same(R**8,s.eye(9))
        T=s.diag(s.sqrt(2),s.sqrt(2),1)
        self.same(y.ptr(R,1),T)
        self.same(y.ptr(R,2),T)
        self.same(R*y.tensor(T,s.eye(3)),y.tensor(s.eye(3),T)*R)
        self.assertEqual(len(y.transport_algebra(R)),2)
        self.assertEqual([len(g) for g in rec.local_lie(R)],[2,2,0])
        report=rec.tower_trace_obstruction(R)
        self.assertFalse(report['arithmetic_pass'])
        self.assertEqual(dict(report['adjacent'])[s.S.One],s.Rational(2,81))
        self.assertEqual(s.simplify(s.trace(R)**2/3),3+4*s.sqrt(2)/3)

    def test_ambient_vs_local(self):
        R,Q=y.example(),y.example(s.I,s.I)
        self.assertEqual(rec.spectral_phases(R,Q),(1,))
        pi=(1,0,3,2)
        self.assertEqual(s.simplify(rec.contraction(Q,pi)-rec.contraction(R,pi)),16)
        for word in [[1,2,-1],[-1,2]*3,[2,1,-2,1,2,-1]]:
            self.assertEqual(s.simplify(s.trace(y.braid(R,3,word))-s.trace(y.braid(Q,3,word))),0)

    def test_covariances(self):
        R=y.bell()
        S=s.Matrix([[1,s.I],[s.I,1]])/s.sqrt(2)
        U=y.tensor(S,S)
        V=y.tensor(S,S.conjugate())
        Q=y.clean(s.I*U*R*U.H)
        self.same(y.pt(Q),s.I*V*y.pt(R)*V.H)
        self.same(y.pt(y.pt(Q,1),1),Q)
        for k in range(1,4):
            self.same(y.ptr(Q**k),s.I**k*S*y.ptr(R**k)*S.H)
        self.assertEqual(rec.degree_two(R),rec.degree_two(Q))
        a,b=y.signature(R),y.signature(Q)
        for key in ('schmidt_rank','schmidt_squared','pt_squared','lie_dimension','flip_overlap2'):
            self.assertEqual(a[key],b[key])
        self.assertIn(s.I,rec.spectral_phases(R,Q))
        self.assertEqual([len(x)for x in rec.local_lie(y.flip(2))],[4,1,3])

    def test_group_recognition(self):
        R=y.phased_flip([[1,s.I],[-1,1]])
        S=s.Matrix([[1,s.I],[s.I,1]])/s.sqrt(2)
        Q=y.clean(y.tensor(S,S)*R*y.tensor(S.H,S.H))
        self.assertEqual(len(rec.grading(Q)),2)
        self.assertEqual(len(rec.grading(y.flip(2))),1)
        self.assertIsNone(rec.grading(y.bell()))
        self.assertIsNone(rec.grading(y.example()))

    def test_enhancement(self):
        R=y.example()
        M=s.diag(1/s.sqrt(2),1/s.sqrt(2),1)
        sol=y.enhancement_equations(R)
        self.same(sol['canonical'],M)
        self.assertTrue(y.enhancement_check(R,M))
        self.assertTrue(y.enhancement_check(R,-3*M,-1,3))
        self.assertTrue(y.markov_checks(R,2,[1,1,1],M))
        self.assertEqual(y.invariant(R,1,[],M),1+s.sqrt(2))
        self.assertEqual(y.invariant(R,2,[1,1,1],M),1-s.sqrt(2))
        self.assertEqual(y.enhancement_equations(y.flip(2))['parameters'],())
        self.assertIsNone(y.enhancement_equations(y.phased_flip([[1,1],[1,s.I]])))

    def test_nonsemisimple(self):
        R=y.glue(s.eye(4),s.eye(1))
        H=s.diag(s.Rational(1,2),s.Rational(1,2),1)
        K=H+y.E(3,0,1)
        self.assertTrue(y.enhancement_check(R,K))
        self.assertFalse(K.is_diagonalizable())
        for word in ([],[1],[1,1],[-1,-1,-1]):
            self.assertEqual(y.invariant(R,2,word,K),y.invariant(R,2,word,H))
        self.assertFalse(y.enhancement_check(R,s.diag(1,0,1)))

    def test_jets(self):
        F=y.flip(2)
        h=s.I*F*y.tensor(y.X,y.Z)
        j=s.I*F*y.tensor(y.Z,y.Z)
        self.assertFalse(jets.obstruction(F,h)['lifts'])
        self.assertTrue(jets.obstruction(F,j)['lifts'])
        self.assertEqual(jets.quad(F,h)[0,6],2)
        with self.assertRaises(ValueError): jets.obstruction(F,F)
        b=jets.tangent_data(y.bell(real=True))
        self.assertEqual((b['tangent'],b['orbit'],b['quotient']),(4,4,0))

    def test_even_arc(self):
        R=even.crossing()
        self.assertTrue(y.verify(R))
        self.same(R**4,s.eye(16))
        self.same(y.ptr(R),2*s.I*(even.P-even.Q))
        mu=(even.P-even.Q)/2
        self.assertTrue(y.enhancement_check(R,mu,s.I))
        self.assertEqual(y.invariant(R,1,[],mu,s.I),0)
        self.assertEqual(y.invariant(R,2,[1,1],mu,s.I),4)
        self.assertNotEqual(s.trace(y.flip(4)*R),s.trace(y.flip(4)*even.crossing(1)))
        self.assertEqual(len(rec.spectral_phases(R,even.crossing(1))),4)

