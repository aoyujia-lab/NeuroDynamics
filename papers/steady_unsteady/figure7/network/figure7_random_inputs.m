function figure7_random_inputs(controlResults,outputDirectory)
% Run the 60 S20 random-site simulations after figure7_simulation_workstation.
% Reuse completed jobs only within the same model and timing configuration.
arguments
    controlResults (1,1) string
    outputDirectory (1,1) string {mustBeNonzeroLengthText}
end
oldPath = path;
restore = onCleanup(@()path(oldPath));
addpath(fullfile(fileparts(mfilename('fullpath')),'funcs'));
R = figure7_sc_archive(controlResults);
[mask,sites,base] = figure7_random_sites();
assert(isequal(find(base),R.SC.input_ids{1}(:)),'VIS/SMN selection differs.');
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
design = fullfile(outputDirectory,'random_design.mat');
C = R.C;
F = R.F;
D = R.D;
weights = R.SC.weights;
if isfile(design)
    old = load(design);
    assert(isequaln(old.C,C) && isequaln(old.F,F) && isequaln(old.D,D) && ...
        isequal(old.weights,weights) && isequal(old.mask,mask), ...
        'Model or inputs differ. Use a new output directory.');
else
    assert(isempty(dir(fullfile(outputDirectory,'seed_*.mat'))), ...
        'Choose a fresh folder. Use figure7_supplement to read existing archives.');
    save(design,'C','F','D','weights','mask','sites');
end
pulses = figure7_seed_protocols(C,F,D);
for seed = 1:20
    input = mask(:,seed);
    for k = 1:3
        file = fullfile(outputDirectory,sprintf('seed_%02d_c%d.mat',seed,k));
        if isfile(file)
            figure7_read_random_run(file,seed,k,input);
            continue
        end
        % Rest uses the same noise and parcel set with both inputs off.
        [B.bold,B.info] = figure7_network_bold(C,F,weights,pulses{k}, ...
            repmat(double(input),1,2),C.jr.stim*(k>1),seed,Inf);
        B.input = input;
        assert(B.info.valid && B.info.complete && isequal(size(B.bold),[290 360]) ...
            && all(isfinite(B.bold),'all'),'Simulation failed at seed %d, condition %d.',seed,k);
        save(file,'B','seed','k','-v7');
        fprintf('Saved seed %d of 20, condition %d of 3.\n',seed,k);
    end
end
end
