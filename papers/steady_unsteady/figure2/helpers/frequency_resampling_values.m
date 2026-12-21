function S = frequency_resampling_values(values,f,names,legacy)
% LMM estimates and paired-bootstrap CIs; significance uses sign flips.
S=condition_spectral_tests(values,names,nchoosek(1:numel(names),2),10000,1,false);
if nargin<4, legacy=balanced_lmm_contrasts(values,fliplr(S.pairs)); end
for field={'estimate','t','se','df'}
    name=field{1}; S.(name)=legacy.(name);
end
S.freq=f(:);
S.estimate_model='Random-intercept REML LMM';
end
