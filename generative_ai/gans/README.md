# Generative Adversarial Networks

Minimax game: generator G maps noise → data; discriminator D classifies real vs fake.
min_G max_D  E[log D(x)] + E[log(1 − D(G(z)))]. `gan_toy.py` shows it end-to-end.

## Map models
- **StyleGAN3**: style-based generator (per-layer AdaIN/mod-demod), alias-free; the face-generation benchmark; latent space enables editing.
- **CycleGAN**: *unpaired* image↔image translation via cycle-consistency loss ‖F(G(x)) − x‖.
- **Pix2Pix**: *paired* translation (edges→photo) = conditional GAN + L1 loss.
- **BigGAN**: class-conditional ImageNet generation at scale; truncation trick trades diversity for fidelity.

## Failure modes & fixes
Mode collapse (unrolled GANs, minibatch stddev), vanishing gradients (non-saturating loss, WGAN-GP), instability (spectral norm, TTUR, R1 penalty).
