from melanin.models.spookynet import SpookyNet


def create_model(cfg):
    """
    Create a SpookyNet model from configuration.
    
    Args:
        cfg: OmegaConf configuration object
        
    Returns:
        SpookyNet model instance
    """
    spookynet_args = dict(
        activation=cfg.model.activation,
        num_features=cfg.model.num_features,
        num_basis_functions=cfg.model.num_basis_functions,
        num_modules=cfg.model.num_modules,
        num_residual_electron=cfg.model.num_residual_electron,
        num_residual_pre=cfg.model.num_residual_pre,
        num_residual_local_x=cfg.model.num_residual_local_x,
        num_residual_local_s=cfg.model.num_residual_local_s,
        num_residual_local_p=cfg.model.num_residual_local_p,
        num_residual_local_d=cfg.model.num_residual_local_d,
        num_residual_local=cfg.model.num_residual_local,
        num_residual_nonlocal_q=cfg.model.num_residual_nonlocal_q,
        num_residual_nonlocal_k=cfg.model.num_residual_nonlocal_k,
        num_residual_nonlocal_v=cfg.model.num_residual_nonlocal_v,
        num_residual_post=cfg.model.num_residual_post,
        num_residual_output=cfg.model.num_residual_output,
        basis_functions=cfg.model.basis_functions,
        exp_weighting=cfg.model.exp_weighting,
        cutoff=cfg.model.cutoff,
        lr_cutoff=cfg.model.lr_cutoff,
        use_zbl_repulsion=cfg.model.use_zbl_repulsion,
        use_electrostatics=cfg.model.use_electrostatics,
        use_d4_dispersion=cfg.model.use_d4_dispersion,
        use_irreps=cfg.model.use_irreps,
        use_nonlinear_embedding=cfg.model.use_nonlinear_embedding,
        compute_d4_atomic=cfg.model.compute_d4_atomic,
        module_keep_prob=cfg.model.module_keep_prob,
        Zmax=cfg.model.Zmax,
        zero_init=cfg.model.zero_init,
    )
    
    model = SpookyNet(**spookynet_args)
    
    return model
