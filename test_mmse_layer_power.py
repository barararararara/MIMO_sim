"""Exercise the production capacity routine against an independent LMMSE reference."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
import Channel_function_gpu as ch

class MMSEPowerTests(unittest.TestCase):
    def run_case(self, ratios):
        cfg=ch.SystemConfig(device=torch.device('cpu'), U=2,V=2,K=len(ratios),Pt_mW=2.,P_noise_mW=.3)
        estimate=np.diag([2.,1.]).astype(complex)
        truth=np.array([[1+.2j,.7-.1j],[.3+.4j,1.2-.3j]])
        h=torch.tensor(np.repeat(estimate[None,:,:,None],len(ratios),axis=3))
        ht=torch.tensor(np.repeat(truth[None,:,:,None],len(ratios),axis=3))
        seq=iter(ratios)
        def allocation(*args):
            p=next(seq);return np.array(p),len(p)
        matrices=[];inv=torch.linalg.inv
        def capture(x):
            matrices.append(x.detach().numpy());return inv(x)
        with patch.object(torch.linalg,'inv',side_effect=capture):
            result=ch.calc_channel_capacity_hybrid_all_data(h,ht,cfg,allocation,rx_noise=False)
        expected=[]
        for p in ratios:
            n=len(p)
            if not n:
                expected.append(0.);continue
            g=truth[:,:n];cov=cfg.Pt_mW*np.diag(p)
            # Receive-space covariance expression, independent of implemented regularizer.
            w=cov@g.conj().T@np.linalg.inv(g@cov@g.conj().T+cfg.P_noise_mW*np.eye(2))
            b=w@g@np.sqrt(cov)
            signal=np.abs(np.diag(b))**2
            interference=np.sum(np.abs(b)**2,axis=1)-signal
            noise=cfg.P_noise_mW*np.sum(np.abs(w)**2,axis=1)
            expected.append(np.log2(1+signal/(interference+noise)).sum())
        np.testing.assert_allclose(result[0],[np.mean(expected)],rtol=1e-6,atol=1e-8)
        self.assertTrue(np.isfinite(result[0]).all())
        return matrices[0],truth,cfg

    def test_unequal_power_regularizer_and_capacity(self):
        matrices,g,cfg=self.run_case([[.9,.1]])
        reg=matrices[0]-g.conj().T@g
        np.testing.assert_allclose(reg,np.diag(.3/(2*np.array([.9,.1]))),atol=1e-12)
        self.assertGreater(abs(reg[0,0]-reg[1,1]),1.)

    def test_equal_power_matches_legacy_regularizer(self):
        matrices,g,cfg=self.run_case([[.5,.5]])
        np.testing.assert_allclose(matrices[0]-g.conj().T@g,np.eye(2)*2*.3/2,atol=1e-12)

    def test_padding_and_zero_layer(self):
        self.run_case([[.9,.1],[1.],[]])

if __name__=='__main__': unittest.main()
