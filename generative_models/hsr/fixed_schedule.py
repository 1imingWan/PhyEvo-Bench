"""Native UniPC tensor updates with precomputed fixed-schedule scalar coefficients.

Only schedule-dependent coefficients are cached. Model outputs, history,
HSR updates, predictor/corrector tensor arithmetic, and final latent are
computed at runtime. See generative_models/skyreels/fm_solvers_unipc.py for the original formulas.
"""
import torch
from generative_models.skyreels.fm_solvers_unipc import FlowUniPCMultistepScheduler


class FixedScheduleUniPC(FlowUniPCMultistepScheduler):
    def __init__(self, schedule):
        super().__init__()
        self.fixed_schedule = schedule

    def set_timesteps(self, num_inference_steps, device=None, shift=None, **kwargs):
        if num_inference_steps != self.fixed_schedule['num_inference_steps'] or shift != self.fixed_schedule['shift']:
            raise ValueError('The recorded coefficients require the original sampling schedule.')
        super().set_timesteps(num_inference_steps, device=device, shift=shift, **kwargs)
        if not torch.equal(self.sigmas.cpu(), self.fixed_schedule['sigmas']):
            raise ValueError('Sampling sigmas differ from the recorded schedule.')
        if not torch.equal(self.timesteps.cpu(), self.fixed_schedule['timesteps']):
            raise ValueError('Sampling timesteps differ from the recorded schedule.')

    def coefficients(self, name, order):
        values = self.fixed_schedule['coefficients'][self.step_index][name]
        if order != values['order']:
            raise ValueError('Sampling order differs from the original schedule.')
        return values

    def multistep_uni_p_bh_update(self, model_output, *args, sample=None, order=None, **kwargs):
        c = self.coefficients('multistep_uni_p_bh_update', order)
        x = sample
        m0 = self.model_outputs[-1]
        differences = [(self.model_outputs[-(i + 1)] - m0) / c['rks'][i - 1] for i in range(1, order)]
        if differences:
            differences = torch.stack(differences, dim=1)
            rhos = c['rhos_p'].to(device=x.device, dtype=x.dtype)
            pred_res = torch.einsum('k,bkc...->bc...', rhos, differences)
        else:
            pred_res = 0
        x_t = c['sigma_t'] / c['sigma_s0'] * x - c['alpha_t'] * c['h_phi_1'] * m0
        return (x_t - c['alpha_t'] * c['B_h'] * pred_res).to(x.dtype)

    def multistep_uni_c_bh_update(self, this_model_output, *args, last_sample=None, this_sample=None, order=None, **kwargs):
        c = self.coefficients('multistep_uni_c_bh_update', order)
        x = last_sample
        m0 = self.model_outputs[-1]
        differences = [(self.model_outputs[-(i + 1)] - m0) / c['rks'][i - 1] for i in range(1, order)]
        rhos = c['rhos_c'].to(device=x.device, dtype=x.dtype)
        if differences:
            differences = torch.stack(differences, dim=1)
            corr_res = torch.einsum('k,bkc...->bc...', rhos[:-1], differences)
        else:
            corr_res = 0
        x_t = c['sigma_t'] / c['sigma_s0'] * x - c['alpha_t'] * c['h_phi_1'] * m0
        delta = this_model_output - m0
        return (x_t - c['alpha_t'] * c['B_h'] * (corr_res + rhos[-1] * delta)).to(x.dtype)
