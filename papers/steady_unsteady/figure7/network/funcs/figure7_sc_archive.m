function R = figure7_sc_archive(source)
% Load a completed structural-control run and check the S20 design.
file = source;
if isfolder(source)
    file = fullfile(source,'figure6_summary.mat');
    if ~isfile(file), file = fullfile(source,'figure6_simulation_results.mat'); end
end
assert(isfile(file),'Missing Figure 7 control archive: %s',file);
data = load(file,'R');
R = data.R;
assert(R.all_complete && all(R.status==1,'all') && strcmp(R.F.run_mode,'full') && ...
    isequal(R.F.seeds(:)',1:20) && isequal(R.D.width(2:3),[1 1]) && ...
    R.D.right_unsteady_shift==0 && R.C.jr.stim==.25 && ...
    isequal([R.C.jr.alpha R.C.jr.beta R.C.jr.r0],[.5 .25 .56]) && ...
    R.F.nfft==512 && R.C.data.FS==.5 && isequal(size(R.class_power),[9 20 2 2]), ...
    'Use the complete default-gain, amplitude 0.25 structural controls.');
end
