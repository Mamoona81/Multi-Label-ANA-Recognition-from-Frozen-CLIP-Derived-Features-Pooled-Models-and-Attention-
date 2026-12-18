import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from ana_mlp import ANAMLP, THRESHOLD, fit, load_checkpoint, predict


class SelectedModelTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(3)

    def tokens(self, n=4):
        return np.random.default_rng(7).normal(size=(n,257,1024)).astype(np.float16)

    def test_selected_parameter_count_and_output_shape(self):
        model=ANAMLP().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),526600)
        self.assertEqual(model(torch.from_numpy(self.tokens())).shape,(4,8))

    def test_pooling_normalizes_before_averaging(self):
        x=self.tokens(2).astype(np.float32)
        x[:,1]*=10
        normalized=x/np.linalg.norm(x,axis=-1,keepdims=True)
        expected=np.concatenate([normalized[:,0],normalized[:,1:].mean(1)],axis=1)
        np.testing.assert_allclose(ANAMLP.pool(torch.from_numpy(x)),expected,atol=2e-7,rtol=1e-5)

    def test_training_only_scaler_matches_population_statistics(self):
        x=self.tokens(6);model=ANAMLP();model.fit_scaler(x[:4])
        z=ANAMLP.pool(torch.from_numpy(x[:4])).double().numpy()
        expected=z.std(axis=0);expected=np.where(expected**2>1e-12,expected,1)
        np.testing.assert_allclose(model.pooled_center,z.mean(axis=0),atol=1e-8)
        np.testing.assert_allclose(model.pooled_scale,expected,atol=1e-8)
        before=model.pooled_center.clone();predict(model,x[4:])
        torch.testing.assert_close(model.pooled_center,before,atol=0,rtol=0)

    def test_checkpoint_round_trip_and_fixed_multilabel_threshold(self):
        x=self.tokens();model=ANAMLP().eval();model.fit_scaler(x)
        with torch.no_grad():
            model.head[-1].weight.zero_();model.head[-1].bias.fill_(0.)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.pt';torch.save(model.state_dict(),path)
            first,pred=predict(model,x);second,other=predict(load_checkpoint(path),x)
        np.testing.assert_array_equal(first,second);np.testing.assert_array_equal(pred,other)
        self.assertTrue(pred.all());self.assertEqual(THRESHOLD,.30)

    def test_invalid_tokens_labels_and_seed_fail(self):
        model=ANAMLP()
        for x in [np.zeros((1,257,1024)),np.full((1,257,1024),np.nan),np.ones((1,257,768))]:
            with self.assertRaises(ValueError):model(torch.as_tensor(x))
        with self.assertRaises(ValueError):fit(self.tokens(),np.full((4,8),2))
        with self.assertRaises(ValueError):fit(self.tokens(),np.zeros((4,8)),named_seed=1)

    def test_fixed_refit_is_deterministic_and_has_22_epochs(self):
        x=self.tokens();y=np.tile([[1]*8,[0]*8],(2,1))
        first,h1=fit(x,y);second,h2=fit(x,y)
        self.assertEqual(len(h1),22);self.assertEqual(h1,h2)
        for key,value in first.state_dict().items():
            torch.testing.assert_close(value,second.state_dict()[key],atol=0,rtol=0)

    def test_checkpoint_rejects_invalid_scale(self):
        model=ANAMLP();model.pooled_scale.zero_()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.pt';torch.save(model.state_dict(),path)
            with self.assertRaises(ValueError):load_checkpoint(path)


if __name__=='__main__':unittest.main()
