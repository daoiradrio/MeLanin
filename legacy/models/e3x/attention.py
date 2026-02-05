import e3x
import jax
import functools

import flax.linen as nn
import jax.numpy as jnp



class Attention(nn.Module):

    num_feats: int
    num_rbf: int
    l_max: int
    d_cut: int
    num_interact: int
    num_qkv_feats: int
    max_atomic_number: int=118
    num_heads: int=4
    use_qkv_bias: bool=True
    use_basis_bias: bool=True
    use_output_bias: bool=True
    use_rel_pos_encoding: bool=True


    def calc_energy(self, atomic_numbers, coords, dst_idx, src_idx, batch_size, batch_segments):
        
        coords_dst = e3x.ops.gather_dst(coords, dst_idx=dst_idx)
        coords_src = e3x.ops.gather_src(coords, src_idx=src_idx)
        displacements = coords_src - coords_dst

        rbf = e3x.nn.basis(
            displacements,
            num=self.num_rbf,
            max_degree=self.l_max,
            radial_fn=e3x.nn.basic_gaussian,
            cutoff_fn=functools.partial(e3x.nn.smooth_cutoff, cutoff=self.d_cut)
        )

        x = e3x.nn.Embed(num_embeddings=self.max_atomic_number+1, features=self.num_feats)(atomic_numbers)

        for i in range(self.num_interact):
            if i == self.num_interact - 1:
                x_ = e3x.nn.SelfAttention(
                    max_degree=0,
                    num_heads=self.num_heads,
                    qkv_features=self.num_qkv_feats,
                    use_basis_bias=self.use_basis_bias,
                    output_use_bias=self.use_output_bias,
                    query_use_bias=self.use_qkv_bias,
                    key_use_bias=self.use_qkv_bias,
                    value_use_bias=self.use_qkv_bias,
                    use_relative_positional_encoding_qk=self.use_rel_pos_encoding,
                    use_relative_positional_encoding_v=self.use_rel_pos_encoding,
                    include_pseudotensors=False
                )(
                    inputs=x,
                    basis=rbf,
                    dst_idx=dst_idx,
                    src_idx=src_idx
                )
                x = e3x.nn.change_max_degree_or_type(x, max_degree=0, include_pseudotensors=False)
            else:
                x_ = e3x.nn.SelfAttention(
                    max_degree=self.l_max,
                    num_heads=self.num_heads,
                    qkv_features=self.num_qkv_feats,
                    use_basis_bias=self.use_basis_bias,
                    output_use_bias=self.use_output_bias,
                    query_use_bias=self.use_qkv_bias,
                    key_use_bias=self.use_qkv_bias,
                    value_use_bias=self.use_qkv_bias,
                    use_relative_positional_encoding_qk=self.use_rel_pos_encoding,
                    use_relative_positional_encoding_v=self.use_rel_pos_encoding
                )(
                    inputs=x,
                    basis=rbf,
                    dst_idx=dst_idx,
                    src_idx=src_idx,
                )
            x_ = e3x.nn.add(x, x_)
            x_ = e3x.nn.Dense(self.num_feats)(x_)
            x_ = e3x.nn.silu(x_)
            x_ = e3x.nn.Dense(self.num_feats, kernel_init=jax.nn.initializers.zeros)(x_)
            x = e3x.nn.add(x, x_)

        element_bias = self.param("element_bias", lambda rng, shape: jnp.zeros(shape), (self.max_atomic_number + 1))
        atomic_energies = nn.Dense(features=1, use_bias=False, kernel_init=jax.nn.initializers.zeros)(x)
        atomic_energies = jnp.squeeze(atomic_energies, axis=(-1, -2, -3))
        atomic_energies += element_bias[atomic_numbers]

        energy = jax.ops.segment_sum(atomic_energies, segment_ids=batch_segments, num_segments=batch_size)

        return -jnp.sum(energy), energy


    @nn.compact
    def __call__(self, atomic_numbers, coords, dst_idx, src_idx, batch_size=None, batch_segments=None):
        
        if batch_segments is None:
            batch_segments = jnp.zeros_like(atomic_numbers)
        
        calc_energy_and_forces = jax.value_and_grad(self.calc_energy, has_aux=True, argnums=1)
        (_, energy), forces = calc_energy_and_forces(atomic_numbers, coords, dst_idx, src_idx, batch_size, batch_segments)

        return energy, forces
