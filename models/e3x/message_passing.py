import jax
import e3x
import functools

import flax.linen as nn
import jax.numpy as jnp



class MessagePassing(nn.Module):

    num_feats: int
    num_rbf: int
    num_interact: int
    d_cut: float
    l_max: int
    max_atomic_number: int=118


    def energy(self, atomic_numbers, coords, dst_idx, src_idx, batch_size, batch_segments):

        coords_dst = e3x.ops.gather_dst(coords, dst_idx=dst_idx)
        coords_src = e3x.ops.gather_src(coords, src_idx=src_idx)
        displacements = coords_src - coords_dst

        rbf = e3x.nn.basis(
            displacements,
            num=self.num_rbf,
            max_degree=self.l_max,
            radial_fn=e3x.nn.reciprocal_bernstein,
            cutoff_fn=functools.partial(e3x.nn.smooth_cutoff, cutoff=self.d_cut)
        )

        #print()
        #print(rbf.shape)
        #print()

        x = e3x.nn.Embed(num_embeddings=self.max_atomic_number+1, features=self.num_feats)(atomic_numbers)

        '''
        print()
        print(self.num_interact)
        print()
        '''

        for i in range(self.num_interact):
            if i == self.num_interact - 1:
                #'''
                #print(i, 1)
                #print(x.shape)
                #print(rbf.shape)
                #print()
                #'''
                x_ = e3x.nn.MessagePass(max_degree=0, include_pseudotensors=False)(x, rbf, dst_idx=dst_idx, src_idx=src_idx)
                x = e3x.nn.change_max_degree_or_type(x, max_degree=0, include_pseudotensors=False)
                #'''
                #print(i, 2)
                #print(x.shape)
                #print(rbf.shape)
                #print()
                #'''
            else:
                #'''
                #print(i, 3)
                #print(x.shape)
                #print(rbf.shape)
                #print()
                #'''
                x_ = e3x.nn.MessagePass()(x, rbf, dst_idx=dst_idx, src_idx=src_idx)
                #print(i, 4)
                #print(x.shape)
                #print(rbf.shape)
                #print()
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
        
        calc_energy_and_forces = jax.value_and_grad(self.energy, has_aux=True, argnums=1)
        (_, energy), forces = calc_energy_and_forces(atomic_numbers, coords, dst_idx, src_idx, batch_size, batch_segments)

        return energy, forces
