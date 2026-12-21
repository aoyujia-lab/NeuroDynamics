function [HZ,file] = hznu_hrf_inputs(P,cohort,recalculate)
% Figures 4 and 5 share the same canonical and flexible six-run estimates.
P.data.replication_roi_psc = char(fileparts(cohort.complete));
[~,revision] = fileparts(P.results.revision);
P.results.revision = char(fullfile(cohort.out,'Results',revision));
file = fullfile(P.results.revision,'figure3_hznu_hrf_task_band','HZNU_HRF_results_nfft2048.mat');
HZ = hznu_hrf_residual(P,recalculate,20);
assert(numel(HZ.R)==6 && all(arrayfun(@(r) nnz(r.eligible)==20,HZ.R)), ...
    'All six HRF runs must contain the complete HZNU cohort.');
end
