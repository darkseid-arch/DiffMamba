"""Explicit target-machine numerical checks. Not run during release preparation."""
import argparse
import io
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backend', choices=['torch', 'cuda'], default='torch')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from gpu_runtime import require_device, Precision
    from diffmamba.scan import selective_scan_torch
    from diffmamba.camamba import diagonal_orders
    from diffmamba.sdam import SemanticDiffusionConv
    from diffmamba.losses import segmentation_loss, boundary_targets
    from diffmamba.model import DiffMamba
    from diffmamba.inference import predict
    device = require_device(args.device)
    torch.manual_seed(17)
    # Independent serial recurrence: chunked implementation must agree across
    # chunk boundaries and in gradients, including a non-power-of-two length.
    u = torch.randn(2, 4, 19, device=device, requires_grad=True)
    dt = torch.rand_like(u, requires_grad=True)
    a = -torch.rand(4, 3, device=device, requires_grad=True)
    b = torch.randn(2, 3, 19, device=device, requires_grad=True)
    c = torch.randn_like(b, requires_grad=True)
    d = torch.rand(4, device=device, requires_grad=True)
    got = selective_scan_torch(u, dt, a, b, c, d, chunk_size=7)
    state, output = torch.zeros(2, 4, 3, device=device), []
    for i in range(19):
        state = torch.exp(dt[:, :, i, None] * a[None]) * state + dt[:, :, i, None] * b[:, None, :, i] * u[:, :, i, None]
        output.append((state * c[:, None, :, i]).sum(-1) + d * u[:, :, i])
    expected = torch.stack(output, -1)
    torch.testing.assert_close(got, expected, rtol=2e-4, atol=2e-5)
    variables = (u, dt, a, b, c, d)
    actual_grad = torch.autograd.grad(got.square().mean(), variables, retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().mean(), variables)
    for left, right in zip(actual_grad, expected_grad):
        torch.testing.assert_close(left, right, rtol=5e-4, atol=5e-5)
    if args.backend == 'cuda':
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        accelerated = selective_scan_fn(u.detach(), dt.detach(), a.detach(), b.detach(), c.detach(), d.detach())
        torch.testing.assert_close(accelerated, got.detach(), rtol=5e-4, atol=5e-5)
    for order in diagonal_orders(3, 5, device):
        assert torch.equal(order.sort().values, torch.arange(15, device=device))
        assert torch.equal(order[order.argsort()], torch.arange(15, device=device))
    diffusion = SemanticDiffusionConv().to(device)
    constant = torch.ones(1, 8, 7, 9, device=device)
    torch.testing.assert_close(diffusion(constant, torch.randn_like(constant)), torch.zeros_like(constant))
    labels = torch.tensor([[[0, 0, 1], [0, 255, 1], [0, 0, 1]]], device=device)
    edge, valid = boundary_targets(labels)
    assert not valid[0, 1, 1] and not valid[0, 0, 1] and edge[0, 0, 2]
    cfg = {'encoder': 'compact', 'num_classes': 3, 'widths': [8, 16, 24, 32, 48],
           'heads': 2, 'views': 2, 'token_grid': 4, 'alignment_grid': 4, 'state_dim': 3,
           'backend': args.backend, 'imagenet_normalize': False, 'freeze_bn': True}
    model = DiffMamba(cfg).to(device).train()
    image = torch.rand(2, 3, 33, 35, device=device)
    target = torch.randint(0, 3, (2, 33, 35), device=device)
    target[:, :2] = 255
    result = model(image)
    assert result['logits'].shape == (2, 3, 33, 35)
    assert result['boundary'].shape == (2, 1, 33, 35)
    loss, _ = segmentation_loss(result, target)
    assert torch.isfinite(loss)
    loss.backward()
    for name in ('local.', 'epsm.', 'global_encoder.', 'sdam.', 'camamba.', 'head.', 'boundary_head.'):
        grads = [p.grad for key, p in model.named_parameters() if key.startswith(name) and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), name
        assert any(g.abs().sum() > 0 for g in grads), name
    ignored = torch.full_like(target, 255)
    output = {'logits': torch.randn_like(result['logits'], requires_grad=True),
              'boundary': torch.randn_like(result['boundary'], requires_grad=True)}
    zero, _ = segmentation_loss(output, ignored)
    assert zero == 0
    zero.backward()
    assert output['logits'].grad.abs().sum() == 0 and output['boundary'].grad.abs().sum() == 0
    model.eval()
    probability = predict(model, image[0].detach().cpu(), Precision(device), size=32, overlap=8)
    assert probability.shape == (3, 33, 35) and torch.isfinite(probability).all()
    torch.testing.assert_close(probability.sum(0), torch.ones(33, 35), rtol=1e-4, atol=1e-5)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = DiffMamba(cfg).to(device).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True, map_location=device))
    with torch.no_grad():
        torch.testing.assert_close(model(image)['logits'], restored(image)['logits'])
    print('Runtime checks passed on ' + str(device) + '; synthetic numerical checks only, not benchmark results.')


if __name__ == '__main__':
    main()
