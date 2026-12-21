clear; clc;

%% Setup: joint input-intensity and gain simulation
folder = fileparts(mfilename('fullpath'));
addpath(fullfile(folder, 'funcs'));

F.run_mode = 'full';               % Use smoke mode for a four-configuration smoke test.
F.n_workers = 12;                  % Parallelize configurations within each seed. Use 0 for serial execution.
F.seeds = 1:20;
F.n_steps = 31;
F.control_steps = 7;
F.input_levels = linspace(0, .5, 11);
F.input_gain_levels = [.5 1 1.5];

% Keep the input files beside this script.
F.sc_file = fullfile(folder, 'averageConnectivity_Fpt.mat');
F.event_file = fullfile(folder, 'unsteady_events.csv');
F.atlas_file = fullfile(folder, 'Glasser360_CABNP_networks.tsv');
result_name = 'simulation_results_joint_intensity_0to0p5_step0p05';
F.output_root = fullfile(folder, 'results', result_name);

%% PSD, coherence and stimulus settings
F.nfft = 512;
F.frequency_limits = [.009765625 .25];
F.target_frequencies = [1/12 1/8];
F.welch_window = 116;
F.welch_overlap = 58;
F.drop_TR = 10;
F.balloon_trim_sec = 60;
F.steady_pulse_width = 1;
F.unsteady_pulse_width = 1;
F.right_unsteady_shift = 0;
F.sc_null_seed = 7300;
F.alternative_input_seed = 9200;
F.strength_tolerance = 1e-8;
F.strength_iterations = 5000;
F.networks = {'VIS', 'SMN', 'CON', 'DAN', 'LAN', 'FPN', 'AUD', 'DMN', 'MMN', 'ORA'};
F.protocols = {'Rest', 'Steady', 'Unsteady'};
F.sc_names = {'Empirical', 'SC zero', 'Strength-matched shuffled'};
F.balloon = struct('taus', .65, 'tauf', .41, 'tauo', .98, 'nu', 40.3, 'r0', 25, ...
    'alpha', .32, 'epsilon', .5, 'E0', .4, 'TE', .04, 'V0', .04);
F.empirical_validation = false;     % The workstation runs simulations using the supplied model inputs.

%% Jansen-Rit parameters: same as params_main
C.data.TR = 2;
C.data.FS = 1 / C.data.TR;
C.data.nTR = 290;
C.data.nROI = 360;
C.data.excludesubjects = [2 35];     % Retain the original participant exclusions for empirical validation.
C.jr.dt        = 1e-3;
C.jr.teq       = 60;
C.jr.tmax      = 660;
C.jr.downsamp  = 1;
C.jr.seed      = 1;
C.jr.verbose   = false;
C.jr.returnBurn = false;
C.jr.a_vel  = 100;
C.jr.ad_vel = 50;
C.jr.b_vel  = 50;
C.jr.p      = 2;
C.jr.sigma  = 2;
C.jr.C  = 135;
C.jr.C1 = 1;
C.jr.C2 = 0.8;
C.jr.C3 = 0.25;
C.jr.C4 = 0.25;
C.jr.A      = 3.25;
C.jr.B      = 22;
C.jr.alpha  = 0.5;
C.jr.beta  = 0.25;
C.jr.e0 = 2.5;
C.jr.v0 = 6;
C.jr.r0 = 0.56;
C.jr.r1 = 0.56;
C.jr.r2 = 0.56;
C.jr.stim = 0.25;                  % Reference input amplitude.
C.jr.G = 1;

%% Short test settings
F.smoke_seconds = 180;
F.smoke_tmax = 130;
F.smoke_burn = 2;
F.smoke_trim = 2;
F.smoke_jobs = 4;
if strcmp(F.run_mode, 'smoke')
    C.jr.teq = F.smoke_burn;
    C.jr.tmax = F.smoke_tmax;
    F.balloon_trim_sec = F.smoke_trim;
    F.drop_TR = 0;
    F.seeds = 1;
    F.n_workers = 0;
    F.n_steps = 3;
    F.input_levels = [0 C.jr.stim .5];
    F.control_steps = 3;
    F.welch_window = 32;
    F.welch_overlap = 16;
    F.empirical_validation = false;
end

out = fullfile(F.output_root, F.run_mode);
if ~exist(out, 'dir')
    mkdir(out);
end

%% Whole-brain network model: SC and network definitions
% Align structural connectivity to Glasser/CAB-NP by parcel ID.
S = load(F.sc_file, 'Fpt', 'parcelIDs');
atlas = readtable(F.atlas_file, 'FileType', 'text', 'Delimiter', '\t');
labels = erase(string(atlas.GlasserLabel), '_ROI');
[~, order] = ismember(string(S.parcelIDs), labels);
atlas = atlas(order, :);
atlas.SCRow = (1:360)';
atlas.ParcelID = string(S.parcelIDs);

M = 10.^S.Fpt;
M(~isfinite(M)) = 0;
M(1:361:end) = 0;
M = (M + M') / 2;
SC.raw = M;
SC.weights = M ./ sum(M, 2);       % Incoming connectivity weights sum to one for each parcel.

source_networks = {'Visual1', 'Visual2', 'Somatomotor', 'Cingulo-Opercular', ...
    'Dorsal-Attention', 'Language', 'Frontoparietal', 'Auditory', 'Default', ...
    'Posterior-Multimodal', 'Ventral-Multimodal', 'Orbito-Affective'};
target_networks = {'VIS', 'VIS', 'SMN', 'CON', 'DAN', 'LAN', 'FPN', 'AUD', ...
    'DMN', 'MMN', 'MMN', 'ORA'};
SC.group = zeros(360, 1);
for i = 1:numel(source_networks)
    net = strcmp(atlas.CABNPNetwork, source_networks{i});
    SC.group(net) = find(strcmp(F.networks, target_networks{i}));
end
SC.network_names = F.networks;
atlas.Figure7Network = reshape(string(F.networks(SC.group)), [], 1);

% Use VIS and SMN for the main input. Each alternative set has the same number of bilateral parcels.
vis_smn = find(ismember(SC.group, [1 2]));
dan_fpn = find(ismember(SC.group, [4 6]));
dmn = find(SC.group == 8);
input_sets = {vis_smn, vis_smn, dan_fpn, dmn};
SC.input_names = {'VIS_SMN', 'VIS_SMN_matched', 'DAN_FPN_matched', 'DMN_matched'};
hemispheres = {'L', 'R'};
counts = zeros(3, 2);
for i = 1:3
    for h = 1:2
        ids = input_sets{i + 1};
        counts(i, h) = nnz(string(atlas.Hemisphere(ids)) == hemispheres{h});
    end
end
nHalf = min(counts, [], 'all');
rng(F.alternative_input_seed, 'twister');
for i = 2:4
    chosen = [];
    for h = 1:2
        ids = input_sets{i};
        ids = ids(string(atlas.Hemisphere(ids)) == hemispheres{h});
        chosen = [chosen; ids(randperm(numel(ids), nHalf))];
    end
    input_sets{i} = sort(chosen);
end
SC.input_ids = input_sets;
for i = 1:4
    mask = zeros(360, 2);
    mask(input_sets{i}, :) = 1;     % Both stimulus streams enter the same input parcels.
    SC.input_mask{i} = mask;
    atlas.(['Input_' SC.input_names{i}]) = ismember((1:360)', input_sets{i});
end
SC.atlas = atlas;
SC.source_file = F.sc_file;
SC.method = '10.^Fpt; zero diagonal; linear symmetrization; no threshold; row normalization';
SC.maximum_asymmetry = max(abs(M - M'), [], 'all');
SC.minimum_weight = min(M(M > 0));
SC.maximum_weight = max(M, [], 'all');
SC.degree = sum(M > 0, 2);
SC.strength = sum(M, 2);

%% Task design: Rest, Steady, Unsteady
% Present the task after neural burn-in and hemodynamic settling.
duration = C.jr.tmax - F.balloon_trim_sec;
events = readmatrix(F.event_file);
elapsed = (events(:, 1) - events(1, 1)) / 1000;
steady_onsets = {0:12:duration, 2:8:duration};
unsteady_onsets = {round(elapsed(events(:, 2) == 6), 1)', ...
    round(elapsed(events(:, 2) == 9) + F.right_unsteady_shift, 1)'};
for i = 1:2
    t = steady_onsets{i};
    steady_onsets{i} = t(t <= duration - F.steady_pulse_width);
    t = unsteady_onsets{i};
    unsteady_onsets{i} = t(t >= 0 & t <= duration - F.unsteady_pulse_width);
end
D.onsets = {{[], []}, steady_onsets, unsteady_onsets};
D.width = [F.steady_pulse_width F.steady_pulse_width F.unsteady_pulse_width];
D.duration = duration;
D.stimulus_delay = F.balloon_trim_sec;
D.event_file = F.event_file;
D.right_unsteady_shift = F.right_unsteady_shift;
D.note = 'Both stimulus streams enter all selected input parcels.';

%% Setup: joint sweep of one gain and input intensity
% Vary alpha, beta or r0 individually and hold the other two at their reference values.
% For each nonzero task input, use a zero-input Rest run at the same gains.
% Match noise seeds across tasks, Rest and all input amplitudes.
base = [C.jr.alpha C.jr.beta C.jr.r0];
plan.gain_names = {'alpha', 'beta', 'r0'};
plan.gain_values = {unique([linspace(0, 1, F.n_steps) base(1)]), ...
    unique([linspace(0, .5, F.n_steps) base(2)]), ...
    unique([linspace(0, 1, F.n_steps) base(3)])};
plan.input_levels = F.input_levels;
plan.condition_names = {'Steady', 'Unsteady'};
requested = [];
for g = 1:3
    values = plan.gain_values{g};
    plan.joint{g} = zeros(numel(values), numel(F.input_levels), 2);
    for ig = 1:numel(values)
        gains = base;
        gains(g) = values(ig);
        for ia = 1:numel(F.input_levels)
            amplitude = F.input_levels(ia);
            for condition = 1:2
                protocol = condition + 1;
                if amplitude == 0
                    protocol = 1;
                end
                requested(end+1, :) = [gains amplitude protocol 1 1];
                plan.joint{g}(ig, ia, condition) = size(requested, 1);
            end
        end
    end
end
% Add a zero-input baseline for each unique gain configuration.
rest = requested(requested(:, 5) > 1, :);
rest(:, 4:5) = repmat([0 1], size(rest, 1), 1);
requested = [requested; rest];
[jobs, ~, mapping] = unique(requested, 'rows');
for g = 1:3
    indices = plan.joint{g};
    plan.joint{g} = reshape(mapping(indices), size(indices));
end
J = array2table(jobs, 'VariableNames', ...
    {'Alpha', 'Beta', 'R0', 'InputAmplitude', 'Protocol', 'SC', 'InputSet'});
plan.baseline = zeros(height(J), 1);
for job = 1:height(J)
    row = jobs(job, :);
    row(4:5) = [0 1];
    plan.baseline(job) = find(ismember(jobs, row, 'rows'));
end
plan.columns = J.Properties.VariableNames;
plan.note = ['one gain at a time x input intensity; empirical SC; VIS/SMN input; ', ...
    'Steady and Unsteady use a gain-matched, seed-matched Rest'];

%% Analysis: run each seed and save each configuration
definition = fullfile(out, 'analysis_definition.mat');
[C, F, SC, D, J, plan, prior_unsteady] = figure7_resume_definition(definition, C, F, SC, D, J, plan);
if ~isfile(definition)
    assert(isempty(dir(fullfile(out, 'seed_*.mat'))), 'Seed files require their original analysis_definition.mat.');
    save(definition, 'C', 'F', 'SC', 'D', 'J', 'plan', '-v7.3');
end
nJob = height(J);
nROI = height(SC.atlas);
nNet = numel(F.networks);
frequency = (0:F.nfft/2)' * C.data.FS / F.nfft;
keep = find(frequency >= F.frequency_limits(1) & frequency <= F.frequency_limits(2));
keep(end) = [];                    % Omit the Nyquist bin.
frequency = frequency(keep);
nFreq = numel(frequency);
selected = 1:nJob;
if strcmp(F.run_mode, 'smoke')
    % Use Rest, both tasks and one extra parameter value to check the code.
    selected = unique([plan.joint{1}(1,1,1), plan.joint{1}(1,2,1), ...
        plan.joint{1}(1,2,2), plan.joint{2}(2,end,1)]);
end
fprintf('Joint sweep: %d configurations, %d seeds, %d requested simulations.\n', ...
    nJob, numel(F.seeds), numel(selected)*numel(F.seeds));

figure7_run_seeds(out, C, F, SC, D, J, plan, frequency, selected, prior_unsteady);
figure7_publish_definition(definition, C, F, SC, D, J, plan, frequency);

%% Visualization / export: summarize without fitting PLE or drawing figures
% Export full spectra for fitting PLE on the analysis computer.
status = zeros(nJob, numel(F.seeds), 'uint8');
seconds = nan(nJob, numel(F.seeds));
for iseed = 1:numel(F.seeds)
    filename = fullfile(out, sprintf('seed_%03d.mat', F.seeds(iseed)));
    if isfile(filename)
        m = matfile(filename);
        status(:, iseed) = m.done;
        seconds(:, iseed) = m.wall_seconds;
    end
end
counts = sum(status == 1, 2);
invalid = sum(status == 2, 2);
seconds(status == 0) = NaN;
T = [J table(counts, invalid, mean(seconds, 2, 'omitnan'), ...
    'VariableNames', {'ValidSeeds', 'InvalidSeeds', 'MeanSeconds'})];
writetable(T, fullfile(out, 'joint_simulation_status.tsv'), 'FileType', 'text', 'Delimiter', '\t');
complete = all(status(selected, :) > 0, 'all');
fprintf('Completed %d/%d seed-jobs; invalid %d.\n', nnz(status(selected, :) > 0), ...
    numel(selected)*numel(F.seeds), nnz(status(selected, :) == 2));
if complete
    portable = fullfile(out, 'figure6_joint_intensity_results.mat');
    dimensions = struct('network_psd', 'frequency x network x configuration x seed', ...
        'power_roi', 'target band x ROI x configuration x seed', ...
        'variance', 'ROI x configuration x seed');
    save(portable, 'C', 'F', 'SC', 'D', 'J', 'plan', 'frequency', 'status', ...
        'dimensions', 'selected', '-v7.3');
    target = matfile(portable, 'Writable', true);
    target.network_psd(nFreq, nNet, nJob, numel(F.seeds)) = 0;
    target.power_roi(2, nROI, nJob, numel(F.seeds)) = 0;
    target.time_variance(nROI, nJob, numel(F.seeds)) = 0;
    for iseed = 1:numel(F.seeds)
        source = matfile(fullfile(out, sprintf('seed_%03d.mat', F.seeds(iseed))));
        psd = source.network_psd;
        power = source.power_roi;
        variance = source.time_variance;
        bad = status(:, iseed) ~= 1;
        psd(:, :, bad) = NaN;
        power(:, :, bad) = NaN;
        variance(:, bad) = NaN;
        if numel(F.seeds) == 1
            target.network_psd(:, :, :) = psd;
            target.power_roi(:, :, :) = power;
            target.time_variance(:, :) = variance;
        else
            target.network_psd(:, :, :, iseed) = psd;
            target.power_roi(:, :, :, iseed) = power;
            target.time_variance(:, :, iseed) = variance;
        end
    end
    fprintf('Portable result: %s\n', portable);
else
    fprintf('Not all requested jobs finished; rerun the script to resume.\n');
end
