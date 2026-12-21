function S = joint_ple_brain_fdr(S)
% One whole-brain family: background + exponent + all deviations x contrasts.
measures = {S.brain.background_level, S.brain.ple};
for ib = 1:numel(S.brain.band)
    measures{ib+2} = S.brain.band(ib).deviation;
end
nPair = numel(measures{1}.pair);
p = zeros(numel(measures),nPair);
for im = 1:numel(measures)
    p(im,:) = [measures{im}.pair.p_perm];
end
q = spm_P_FDR(p);
for im = 1:numel(measures)
    for ip = 1:nPair
        measures{im}.pair(ip).p_perm_fdr = q(im,ip);
    end
end
S.brain.background_level = measures{1};
S.brain.ple = measures{2};
for ib = 1:numel(S.brain.band)
    S.brain.band(ib).deviation = measures{ib+2};
end
S.meta.brain_fdr_family = 'Background, exponent and all deviations x condition contrasts; one family per dataset.';
S.meta.brain_fdr_n_tests = numel(measures)*nPair;
end
