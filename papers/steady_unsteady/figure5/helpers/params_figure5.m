function F = params_figure5(C)
% Shared settings for the prediction and identification analyses.
F.conditions={'Rest','Steady','Unsteady'};
F.band_names={'0.083 Hz','0.125 Hz','0.01-0.04 Hz','0.0625-0.25 Hz'};
F.band_keys={'peak083','peak125','intrinsic','broad'};
F.feature_names={'PSD 0.083','PSD 0.125','PSD 0.01-0.04','PSD broad','GLM 0.083','GLM 0.125'};
F.rt_feature_indices=[1 2 3 5 6 4];  % Append broad PSD while retaining existing checkpoint indices.
F.n_workers=2;
F.seed=1;
F.ml=C.ml;
F.ml.cvMode='LOSO';
F.ml.enet_alpha_grid=0.05:0.05:1;     % Selected within each outer training set.
F.ml.enet_kfold=10;
F.ml.enet_repeat=10;
F.ml.enet_lambda_ratios=logspace(-4,0,100);
F.rt_refit_reltol=1e-6;
F.alpha_sensitivity_grid=(1:20)/20;
F.ml.enet_n_workers=F.n_workers;
F.ml.enet_seed=F.seed;
F.hznu = params_hznu_hrf();
end
