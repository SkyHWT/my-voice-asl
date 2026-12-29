"""End-to-end checks on artificial scores, never on recorded clips."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import draw, evaluate, rejection, resample
from src.phrase_ranker import features, fit_pairwise, score
from src.benchmark import rank_report
from src.translation_metrics import compare, select_decoder, summarize_votes


class ScoringTests(unittest.TestCase):
    def test_no_target_or_duplicates_in_negative_controls(self):
        labels = np.array([1,2,0])
        i,o = draw(labels, 10, 31, repeats=10)
        self.assertTrue((i[:,:,0]==labels[:,None]).all())
        self.assertFalse((o==labels[:,None,None]).any())
        self.assertFalse((np.diff(np.sort(o),axis=-1)==0).any())
        self.assertFalse((np.diff(np.sort(i),axis=-1)==0).any())

    def test_failed_and_tied(self):
        labels=np.array([0,0,0])
        x=np.array([[9,8,7,6,5],[9,8,7,6,5],[9,9,9,9,9]])
        stats=evaluate(x,draw(labels,4,5),np.array([1,0,1],bool))
        self.assertEqual([1,0,0],stats["top1"].tolist())
        self.assertEqual([1,0,0],stats["top3"].tolist())
        gate=rejection(stats,threshold=.1)
        self.assertAlmostEqual(gate["coverage"],1/3)
        self.assertAlmostEqual(gate["out_of_bank_shown"],1/3)

    def test_paired_intervals(self):
        c=resample([0,0,0,0],["one","one","two","three"])
        self.assertEqual(c["ci95"],[0,0])
        self.assertEqual(c["sources"],3)
        self.assertEqual(c["n"],4)

    def test_full_selection_and_frozen_application(self):
        x=np.zeros((6,32,5))
        y=np.arange(6)
        x[np.arange(6),y]=1
        bg=np.zeros((10,32,5))
        def converted(v,bgname):
            v=max(v,1)
            return features(x[:,:,:v],np.ones((32,v)),bg[:,:,:v])
        w={f"{v}-{b}":[1]+[0]*11 for b in ["ext","short10","short25"] for v in (3,5)}
        args=(y,["a","a","b","c","d","d"],np.ones(len(x),bool),32,converted,w,{"part":y<3})
        report,p=rank_report(*args)
        self.assertEqual(report["chosen"],"3-short10-mean")
        self.assertEqual(report["results"][p["chosen"]]["30"]["top1"]["mean"],1.)
        x[:]=0
        applied,_=rank_report(*args,policy=p)
        self.assertEqual(applied["chosen"],p["chosen"])
        self.assertEqual(applied["results"][p["chosen"]]["30"]["gate"]["threshold"],1)
        self.assertEqual(applied["results"][p["chosen"]]["30"]["top1"]["mean"],0)

    def test_contrast_calibration_and_permutation(self):
        y=np.arange(5)
        x=np.repeat(np.eye(5)[...,None],3,axis=2)
        f=features(x,np.ones((5,3)),np.zeros((5,5,3)))
        w=fit_pairwise(f,y)
        z=score(f,"calibrated",w)
        np.testing.assert_array_equal(z.argmax(1),y)
        np.testing.assert_allclose(score(f[:,::-1],"calibrated",w),z[:,::-1])

    def test_free_metrics(self):
        a=compare(["I am here","Hello"],["I am",""])
        b=compare(["I am here","Hello"],["I am here","hello!"])
        self.assertEqual(a["WER"],.5)
        self.assertEqual(a["empty"],1)
        self.assertEqual(select_decoder(a,b),"consensus")
        self.assertEqual(select_decoder(b,b),"first")
        votes=summarize_votes(["a","b",""],{"a":"S","b":"S"},{"a":"S","b":"M"},[1,1,2],{})
        self.assertEqual(votes["full"],1)
        self.assertEqual(votes["strict"]["n"],3)
        self.assertEqual(votes["partial_or_full"],2)


if __name__=="__main__":
    unittest.main()
