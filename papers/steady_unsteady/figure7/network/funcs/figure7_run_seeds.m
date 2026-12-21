function figure7_run_seeds(out, C, F, SC, D, J, plan, frequency, selected, prior_unsteady, reference)
% Finish one noise seed at a time. The client alone writes seed checkpoints.
if nargin < 11, reference = []; end
unsteady = {D.width(3), D.onsets{3}};
unsteady_jobs = J.Protocol == 3;
joint = isfield(plan, 'joint');
smoke = strcmp(F.run_mode, 'smoke');
[pulses, drive, onsets] = figure7_seed_protocols(C, F, D);
model = struct('C', C, 'F', F, 'SC', SC, 'J', J, 'pulses', {pulses}, 'drive', {drive});
pool = [];
for seed = F.seeds(:)'
    file = fullfile(out, sprintf('seed_%03d.mat', seed));
    if ~isfile(file)
        initialize_seed(file, seed, selected, height(J), height(SC.atlas), ...
            numel(F.networks), numel(frequency));
    end
    done = figure7_resume_seed(file, seed, unsteady_jobs, prior_unsteady, unsteady);
    model.weights = {SC.weights};
    if joint
        figure7_save_seed_design(file, onsets);
    else
        [shuffled, audit] = figure7_shuffled_sc(SC.raw, F, seed);
        model.weights = {SC.weights, zeros(size(SC.weights)), shuffled};
        figure7_save_seed_design(file, onsets, audit);
    end

    result = matfile(file, 'Writable', true);
    if ~isempty(reference) && any(done(reference.destination) == 0)
        done = reuse_empirical(result, seed, done, reference, unsteady, unsteady_jobs);
    end
    pending = selected(done(selected) == 0);
    fprintf('Seed %d: %d/%d configurations already saved.\n', ...
        seed, numel(selected)-numel(pending), numel(selected));
    if ~isempty(pending)
        if F.n_workers > 0 && ~smoke
            if isempty(pool)
                pool = gcp('nocreate');
                if isempty(pool), pool = parpool('Processes', F.n_workers); end
                assert(~isa(pool, 'parallel.ThreadPool'), ...
                    'Figure 7 requires a process-based parallel pool. Close the thread pool and rerun.');
            end
            run_parallel(pool, result, model, seed, pending, F.n_workers);
        else
            run_serial(result, model, seed, pending, smoke);
        end
    end
    done = result.done;
    if all(done(selected) > 0)
        fprintf('Seed %d complete: %d valid, %d invalid configurations.\n', ...
            seed, nnz(done(selected) == 1), nnz(done(selected) == 2));
    end
end
end

function done = reuse_empirical(result, seed, done, reference, unsteady, unsteady_jobs)
file = fullfile(reference.folder, sprintf('seed_%03d.mat', seed));
if ~isfile(file), return; end
source = matfile(file);
status = source.done;
if source.seed ~= seed || numel(status) ~= reference.nJob || any(status == 0)
    return
end
design = reference.unsteady;
if ismember('unsteady_design', who(source))
    design = source.unsteady_design;
end
jobs = reference.destination;
use = done(jobs) == 0 & status(reference.jobs) == 1;
if ~isequal(design, unsteady)
    use = use & ~unsteady_jobs(jobs);
end
if any(use)
    fprintf('Seed %d: reusing %d empirical SC configurations from the joint run.\n', seed, nnz(use));
end
for k = find(use(:))'
    j = reference.jobs(k);
    M.network_psd = source.network_psd(:, :, j);
    M.network_coherence = source.network_coherence(:, :, j);
    M.class_coherence = source.class_coherence(:, :, j);
    M.power_roi = source.power_roi(:, :, j);
    M.stimulus_coherence = source.stimulus_coherence(:, :, j);
    M.variance = source.time_variance(:, j)';
    M.mean_bold = source.mean_bold(:, j)';
    save_configuration(result, seed, jobs(k), uint8(1), source.wall_seconds(j, 1), M);
    done(jobs(k)) = 1;
end
end

function run_parallel(pool, result, model, seed, pending, n_workers)
% Keep at most one outstanding configuration per allocated worker slot.
shared = parallel.pool.Constant(model);
n_slots = min([n_workers, pool.NumWorkers, numel(pending)]);
futures = parallel.FevalFuture.empty(0, 1);
cancel_on_exit = cell(n_slots, 1);
for slot = 1:n_slots
    future = parfeval(pool, @simulate_configuration, 4, shared, seed, pending(slot), Inf);
    futures(slot) = future;
    cancel_on_exit{slot} = onCleanup(@() cancel(future));
end
for k = 1:numel(pending)
    [slot, job, status, seconds, metrics] = fetchNext(futures);
    save_configuration(result, seed, job, status, seconds, metrics);
    next = k + n_slots;
    if next <= numel(pending)
        future = parfeval(pool, @simulate_configuration, 4, shared, seed, pending(next), Inf);
        futures(slot) = future;
        cancel_on_exit{slot} = onCleanup(@() cancel(future));
    end
end
end

function run_serial(result, model, seed, pending, smoke)
seed_timer = tic;
for job = pending(:)'
    remaining = Inf;
    if smoke
        remaining = model.F.smoke_seconds - toc(seed_timer);
        if remaining <= 0, break; end
    end
    [~, status, seconds, metrics] = simulate_configuration(model, seed, job, remaining);
    if status == 0, break; end
    save_configuration(result, seed, job, status, seconds, metrics);
end
end

function [job, status, seconds, metrics] = simulate_configuration(model, seed, job, remaining)
if isa(model, 'parallel.pool.Constant'), model = model.Value; end
previous_threads = maxNumCompThreads(1);
restore_threads = onCleanup(@() maxNumCompThreads(previous_threads)); %#ok<NASGU>
C = model.C;
J = model.J;
C.jr.alpha = J.Alpha(job);
C.jr.beta = J.Beta(job);
C.jr.r0 = J.R0(job);
C.jr.seed = seed;
condition = J.Protocol(job);
input_set = J.InputSet(job);
[bold, info] = figure7_network_bold(C, model.F, model.weights{J.SC(job)}, ...
    model.pulses{condition}, model.SC.input_mask{input_set}, J.InputAmplitude(job), seed, remaining);
seconds = info.seconds;
metrics = [];
status = uint8(0);
if ~info.valid
    status = uint8(2);
elseif info.complete
    metrics = figure7_measure(bold, model.drive{condition}, C, model.F, model.SC, input_set);
    status = uint8(1);
end
end

function save_configuration(result, seed, job, status, seconds, M)
assert(status > 0, 'Seed %d, configuration %d ended without a result.', seed, job);
if status == 1
    result.network_psd(:, :, job) = M.network_psd;
    result.network_coherence(:, :, job) = M.network_coherence;
    result.class_coherence(:, :, job) = M.class_coherence;
    result.power_roi(:, :, job) = M.power_roi;
    result.stimulus_coherence(:, :, job) = M.stimulus_coherence;
    result.time_variance(:, job) = M.variance';
    result.mean_bold(:, job) = M.mean_bold';
end
result.wall_seconds(job, 1) = seconds;
result.done(job, 1) = status;
fprintf('Seed %d, configuration %d: %.1f s, status %d.\n', seed, job, seconds, status);
end

function initialize_seed(file, seed, selected, nJob, nROI, nNet, nFreq)
done = zeros(nJob, 1, 'uint8');
wall_seconds = zeros(nJob, 1);
temporary = [tempname(fileparts(file)) '.mat'];
figure7_save_seed(temporary, seed, done, wall_seconds, selected);
result = matfile(temporary, 'Writable', true);
result.network_psd(nFreq, nNet, nJob) = 0;
result.network_coherence(nFreq, nNet, nJob) = 0;
result.class_coherence(nFreq, 2, nJob) = 0;
result.power_roi(2, nROI, nJob) = 0;
result.stimulus_coherence(2, nNet, nJob) = 0;
result.time_variance(nROI, nJob) = 0;
result.mean_bold(nROI, nJob) = 0;
clear result
[ok, message] = movefile(temporary, file);
assert(ok, 'Could not initialize %s: %s', file, message);
end
