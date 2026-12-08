import json
import unittest
from pathlib import Path
import numpy as np
from regression import features, design, load_rows, fit, predict, gradient, objective, metrics

class RegressionTests(unittest.TestCase):
    def test_gradient_finite_difference(self):
        x=np.array([[1.,2.],[-2.,1.],[.5,-.7]])
        y=np.array([2.,-1.,3.]); w=np.array([.2,.4]); b=.8; alpha=.1; eps=1e-6
        dw,db=gradient(x,y,w,b,alpha)
        for j in range(2):
            delta=np.zeros(2);delta[j]=eps
            numeric=(objective(x,y,w+delta,b,alpha)-objective(x,y,w-delta,b,alpha))/(2*eps)
            self.assertAlmostEqual(dw[j],numeric,places=7)
        self.assertAlmostEqual(db,(objective(x,y,w,b+eps,alpha)-objective(x,y,w,b-eps,alpha))/(2*eps),places=7)

    def test_known_line(self):
        x=np.arange(30,dtype=float).reshape(-1,1);y=300+40*x[:,0]
        m=fit(x,y,alpha=0,steps=2000)
        np.testing.assert_allclose(predict(m,x),y,atol=1e-7)

    def test_constant_column(self):
        x=np.ones((20,2)); y=np.full(20,1700.)
        m=fit(x,y)
        self.assertTrue(np.isfinite(m['scale']).all())
        np.testing.assert_allclose(predict(m,x),y)

    def test_no_label_leakage(self):
        row=load_rows()[0];before=features(row)
        for k in ['cnt','casual','registered','instant','atemp']:
            row[k]='999999'
        self.assertEqual(before,features(row))

    def test_closed_form_agrees(self):
        rows=load_rows()[:584];x=design(rows);y=np.array([float(r['cnt']) for r in rows])
        m=fit(x,y,alpha=.01)
        z=(x-m['mean'])/m['scale'];a=np.column_stack([z,np.ones(len(z))])
        penalty=np.diag([.01]*x.shape[1]+[0])
        coeff=np.linalg.solve(a.T@a/len(a)+penalty,a.T@(y/1000)/len(a))
        np.testing.assert_allclose(predict(m,x),a@coeff*1000,atol=.02)

    def test_chronology_and_artifacts(self):
        r=json.loads(Path('results.json').read_text(encoding='utf-8'));m=json.loads(Path('model.json').read_text(encoding='utf-8'))
        self.assertLess(r['splits']['train']['end'],r['splits']['validation']['start'])
        self.assertLess(r['splits']['validation']['end'],r['splits']['test']['start'])
        self.assertEqual(m['fit_end'],r['splits']['validation']['end'])
        self.assertEqual(m['train_n'],584)
        self.assertEqual(r['selected_alpha'],min(r['candidates'],key=lambda v:v['rmse'])['alpha'])
        x=design(load_rows()[:584]);np.testing.assert_allclose(m['mean'],x.mean(axis=0))
        test=load_rows()[584:];p=predict(m,design(test));np.testing.assert_allclose(p,[v['predicted'] for v in r['predictions']],atol=1e-8)
        self.assertEqual(sum(v['n'] for v in r['splits'].values()),731)

    def test_metric_hand_calculation(self):
        m=metrics([1,3],[2,2]);self.assertEqual(m['mae'],1);self.assertEqual(m['rmse'],1);self.assertEqual(m['r2'],0)

    def test_loss_decreases(self):
        m=json.loads(Path('model.json').read_text(encoding='utf-8'))
        loss=[v[1] for v in m['history']]
        self.assertTrue(all(b<=a+1e-12 for a,b in zip(loss,loss[1:])))

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RegressionTests))
    Path('test-summary.json').write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),success=result.wasSuccessful()),indent=2),encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
