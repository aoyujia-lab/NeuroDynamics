function S = hznu_frequency_lmm(levels, contrasts, f, names, options)
% Fit the same balanced random-intercept REML model as UESTC and ZJU.
% Use actual Rest/Task levels for variance estimation. Resample differences
% in the original arithmetic order, including averaging over runs.
S = condition_spectral_tests(contrasts,names,[1 2],options.n_perm,options.seed,false);
L = balanced_lmm_contrasts(levels,[2 1]);
assert(all(abs(L.estimate-S.estimate) <= 1e-10*max(1,abs(S.estimate))), ...
    'HZNU REML and paired contrasts disagree.');
S.estimate=L.estimate;
S.se=L.se;
S.t=L.t;
S.df=L.df;
S.freq=f;
S.estimate_model='Random-intercept REML LMM';
end
