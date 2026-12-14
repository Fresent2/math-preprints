import Std

/-!
  Arithmetic lemmas for the accompanying manuscripts. Lean 4.24, no Mathlib.
  These results concern the orders of jets, exponents and discrete scales.
  They do not construct operators or prove convergence of field products.
-/

namespace VertexBounds

/-- The retained boundary anti-diagonal at a zero of order k.
    The index j of a time monomial must be < L and < k. -/
def Jet (L k i j : Nat) : Prop :=
  i < L ∧ j < L ∧ i < k ∧ j < k ∧ i + j + 1 = k

theorem noJets {L k : Nat} (h : 2*L ≤ k) : ¬ ∃ i j, Jet L k i j := by
  rintro ⟨i,j,hi,hj,_,_,e⟩
  omega

theorem simpleJet {L i j : Nat} (h : 0 < L) :
    Jet L 1 i j ↔ i = 0 ∧ j = 0 := by
  unfold Jet
  omega

theorem criticalJet {L k i j : Nat} (h : 0 < L) (hc : k+1 = 2*L) :
    Jet L k i j ↔ i+1=L ∧ j+1=L := by
  unfold Jet
  omega

theorem pairedJet {L k : Nat} :
    (∃ i j, Jet L k i j ∧ i < j) ↔ (2 ≤ k ∧ k + 2 ≤ 2*L) := by
  constructor
  · rintro ⟨i,j,hij,lt⟩
    unfold Jet at hij
    omega
  · intro h
    by_cases hsmall : k ≤ L
    · refine ⟨0,k-1,?_,?_⟩
      · unfold Jet
        omega
      · omega
    · refine ⟨k-L,L-1,?_,?_⟩
      · unfold Jet
        omega
      · omega

/-- With k=h-1 and K=H0-1 this is precisely p(2h-2)+1 ≤ 2h
    for p=1+1/(2K), after clearing denominators. -/
theorem radiusExponent (K k : Nat) (hk : k ≤ K) :
    (2*K+1)*(2*k) + 2*K ≤ (2*K)*(2*k+2) := by
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_add, Nat.mul_two]
  omega

/-- Dyadic sum appearing after multiplying the bisection cost by 2^n. -/
def scaleCost : Nat → Nat
  | 0 => 0
  | n+1 => 2*scaleCost n + 1

theorem scaleCostExact (n : Nat) : scaleCost n + 1 = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [scaleCost, Nat.pow_succ, ← ih, Nat.mul_two]
    omega

theorem scaleCostBound (n : Nat) : scaleCost n < 2^n := by
  have h := scaleCostExact n
  omega

/-- After k steps of a two-column choice the total number of nodes
    is at most 2^k, without any input about multiplicities. -/
theorem columnCost (a : Nat → Nat) (base : a 0 ≤ 1)
    (step : ∀ i, a (i+1) ≤ 2*a i) (n : Nat) : a n ≤ 2^n := by
  induction n with
  | zero => exact base
  | succ n ih =>
    rw [Nat.pow_succ, Nat.mul_two]
    have h := step n
    omega

/-- Twice the lower Clebsch--Gordan constraint for opposite
    helicities at jet orders m,n. -/
theorem helicityLower (J m n j : Nat)
    (h₁ : J+1+n ≤ j + m) (h₂ : J+1+m ≤ j + n) :
    J+1+(max m n-min m n) ≤ j := by
  omega

/-- At the boundary the even spin after the odd forbidden channel
    is J+2. -/
theorem nextEven (a b : Nat) (h : 2*a+1 ≤ 2*b) : 2*a+2 ≤ 2*b := by
  omega

/-- Arithmetic of the critical determinacy interval.  With m=3,
    a scaled shift s=a/b lies between 2/3 and 5/6. -/
theorem cubicWindow {a b : Nat} (hb : 0 < b) (h : 3*a = 2*b) :
    4*b ≤ 6*a ∧ 6*a < 5*b := by omega

#print axioms noJets
#print axioms simpleJet
#print axioms criticalJet
#print axioms pairedJet
#print axioms radiusExponent
#print axioms scaleCostExact
#print axioms scaleCostBound
#print axioms columnCost
#print axioms helicityLower
#print axioms nextEven
#print axioms cubicWindow
end VertexBounds
