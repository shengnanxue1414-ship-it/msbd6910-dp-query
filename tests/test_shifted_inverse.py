import itertools
import unittest
import numpy as np
from src.shifted_inverse import sum_profile, selection_profile, distribution, private_median


class ShiftedTests(unittest.TestCase):
    def test_profiles_against_exhaustive_user_deletion(self):
        rng=np.random.default_rng(31)
        for _ in range(50):
            ids=rng.integers(0,4,9);vals=rng.integers(0,10,9)
            users=np.unique(ids)
            for k in [0,1,2,5,10]:
                reference=[]
                for j in range(len(users)+1):
                    answers=[]
                    for subset in itertools.combinations(users,j):
                        left=sorted(vals[~np.isin(ids,subset)],reverse=True)
                        answers.append(sum(left) if k==0 else left[k-1] if len(left)>=k else 0)
                    reference.append(min(answers))
                got=sum_profile(ids,vals) if k==0 else selection_profile(ids,vals,k)
                np.testing.assert_array_equal(got,reference)

    def test_interval_mass_against_direct_exponential_mechanism(self):
        p=np.array([9,6,2,0],dtype=np.int64)
        d=distribution(p,12,4,.5)
        scores=np.array([d.score(r) for r in range(13)])
        probs=np.exp(4/2*scores);probs/=probs.sum()
        for interval,mass in zip(d.intervals,d.probabilities):
            lo,hi,_=interval
            self.assertAlmostEqual(probs[lo:hi+1].sum(),mass)
        draws=d.sample(np.random.default_rng(4),100000)
        empirical=np.bincount(draws,minlength=13)/len(draws)
        self.assertLess(np.abs(empirical-probs).max(),.008)

    def test_scores_and_distribution_under_partial_owner_deletions(self):
        ids=np.array([0,0,1,2]);values=np.array([4,2,3,1],dtype=np.int64)
        for eps in [.3,2,10]:
            for k in [0,1,2,3]:
                make=lambda a,b:sum_profile(a,b) if k==0 else selection_profile(a,b,k)
                a=distribution(make(ids,values),16,eps,.5)
                for owner in np.unique(ids):
                    ix=np.flatnonzero(ids==owner)
                    for m in range(1,len(ix)+1):
                        for removed in itertools.combinations(ix,m):
                            keep=np.ones(len(ids),bool);keep[list(removed)]=False
                            b=distribution(make(ids[keep],values[keep]),16,eps,.5)
                            sa=np.array([a.score(r) for r in range(17)])
                            sb=np.array([b.score(r) for r in range(17)])
                            self.assertLessEqual(np.abs(sa-sb).max(),1)
                            pa=np.exp(eps/2*(sa-sa.max()));pa/=pa.sum()
                            pb=np.exp(eps/2*(sb-sb.max()));pb/=pb.sum()
                            self.assertLessEqual(np.abs(np.log(pa/pb)).max(),eps+1e-10)

    def test_empty_ties_reflection_and_median(self):
        for k in [1,2,10]:
            np.testing.assert_array_equal(selection_profile([],np.array([],dtype=np.int64),k),[0])
        np.testing.assert_array_equal(selection_profile([0,0,1],[3,3,3],1),[3,3,0])
        # Reflection turns MAX of (D-value) into MIN; empty sentinel D.
        ids=np.array([0,0,1]);v=np.array([2,4,8]);D=10
        np.testing.assert_array_equal(D-selection_profile(ids,D-v,1),[2,8,10])
        result,counts=private_median(ids,v,D,16,3,np.random.default_rng(8),200)
        self.assertTrue(np.all((result>=0)&(result<=D)))
        self.assertTrue(np.all((counts>=0)&(counts<=16)))

    def test_median_composed_distribution_on_neighbors(self):
        # Integrate every possible private count; never use the true n as rank.
        D=8;N=8;epsilon=6;beta=.1
        def pmf(dist,domain):
            scores=np.array([dist.score(r) for r in range(domain+1)])
            p=np.exp(dist.epsilon/2*(scores-scores.max()));return p/p.sum()
        def median_pmf(ids,vals):
            count=pmf(distribution(sum_profile(ids,np.ones(len(vals),dtype=np.int64)),N,epsilon/2,beta/2),N)
            result=np.zeros(D+1)
            for n,p in enumerate(count):
                k=max(1,(n+1)//2)
                result+=p*pmf(distribution(selection_profile(ids,vals,k),D,epsilon/2,beta/2),D)
            return result
        a=median_pmf([0,0,1],np.array([2,4,7]))
        b=median_pmf([0,1],np.array([2,7]))
        self.assertLessEqual(np.abs(np.log(a/b)).max(),epsilon+1e-10)

    def test_validation(self):
        for p in [[3,4,0],[3,1],[4,-1,0]]:
            with self.assertRaises(ValueError):distribution(np.array(p),10,1)
        with self.assertRaises(ValueError):selection_profile([1],[2],0)
        with self.assertRaises(ValueError):sum_profile([1],[-1])
