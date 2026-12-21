function result = figure5_svm_permutation(varargin)
% Full-refit within-participant label permutation for UESTC Figure 5A.
% Run manually. The default is 10,000 draws across the four PSD bands.
% Example: figure5_svm_permutation('Workers',12)
% Set Workers to zero for serial execution. Repeating the call resumes a run.
prior = rng;
restore = onCleanup(@() rng(prior)); %#ok<NASGU>
here = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(here);
setup_paths();
P=project_paths();
folder=fullfile(P.results.figure_data,'Figure5','Supplement','Blocked_SVM');
name='UESTC_Figure4A_inputs.mat'; % Archived input name
source=fullfile(folder,name);
parser = inputParser;
addParameter(parser,'InputFile',source);
addParameter(parser,'Permutations',10000,@(x) positive_integer(x) && x<2^31);
addParameter(parser,'Workers',12,@(x) isscalar(x) && isnumeric(x) && ...
    isfinite(x) && x>=0 && x==fix(x));
addParameter(parser,'BatchSize',32,@positive_integer);
addParameter(parser,'OutputDirectory',folder, ...
    @(x) ischar(x) || (isstring(x) && isscalar(x)));
parse(parser,varargin{:});
options = parser.Results;
output = char(options.OutputDirectory);
assert(~isempty(output),'Specify a nonempty output directory.');
if ~isfolder(output), mkdir(output); end
runLock = acquire_lock(fullfile(output,'run.lock')); %#ok<NASGU>
assert(~isempty(which('fitcecoc')) && ~isempty(which('perfcurve')), ...
    'Statistics and Machine Learning Toolbox is required.');

source = char(options.InputFile);
assert(isfile(source),'Run figure5_main(Tasks="classification") or pass InputFile. Missing %s.',source);
data = load(source);
assert(isequal(string(data.band_names(:)), ...
    ["0.083 Hz";"0.125 Hz";"0.01-0.04 Hz";"0.0625-0.25 Hz"]), ...
    'Input band order differs from the manuscript.');
X = data.features;
labels = data.labels;
subjects = data.participant_id;
n = 47;
folds = (1:n)' + (0:2)*n;
assert(isequal(size(X),[141 360 4]) && all(isfinite(X),'all'), ...
    'Unexpected Figure 5A feature dimensions or missing values.');
assert(isequal(subjects,repmat((1:n)',3,1)) && isequal(labels,repelem((1:3)',n)), ...
    'Expected one Rest, Steady and Unsteady scan per participant in the supplied order.');
train = true(3*n,n);
for subject = 1:n
    train(folds(subject,:),subject) = false;
end

settings = struct('method','UESTC full-refit ECOC v1','seed',20261210, ...
    'input_sha256',file_sha256(source),'matlab_version',version);
checkpoint = fullfile(output,'checkpoint.mat');
if isfile(checkpoint)
    stored = load(checkpoint,'state');
    state = stored.state;
    assert(isequal(state.settings,settings), ...
        'Checkpoint settings differ. Use the original inputs/MATLAB build or a new output directory.');
    assert(size(state.nullAUC,2)==4 && all(all(isfinite(state.nullAUC),2) | ...
        all(isnan(state.nullAUC),2)), 'The checkpoint contains incomplete rows.');
else
    rng(1,'twister');
    state.settings = settings;
    state.observed = full_loso(X,labels,folds,train);
    expected = reshape(data.reference_macro_auc,1,[]);
    fprintf('Reference macro-AUC : %s\n',num2str(expected,'%.9f '));
    fprintf('Refitted macro-AUC  : %s\n',num2str(state.observed,'%.9f '));
    assert(all(abs(state.observed-expected)<1e-8), ...
        'Observed AUC differs from the Figure 5A reference. Check the MATLAB environment.');
    state.nullAUC = nan(0,4);
end

if size(state.nullAUC,1)<options.Permutations
    state.nullAUC(size(state.nullAUC,1)+1:options.Permutations,:) = NaN;
end
missing = find(any(isnan(state.nullAUC(1:options.Permutations,:)),2));
fprintf('Completed %d/%d draws. Seed base %d.\n', ...
    options.Permutations-numel(missing),options.Permutations,settings.seed);
save_checkpoint(checkpoint,state);
pool = [];
if ~isempty(missing) && options.Workers>0 && license('test','Distrib_Computing_Toolbox')
    try
        pool = gcp('nocreate');
        if isempty(pool)
            cluster = parcluster('local');
            jobDirectory = fullfile(output,'parallel_jobs');
            if ~isfolder(jobDirectory), mkdir(jobDirectory); end
            cluster.JobStorageLocation = jobDirectory;
            cluster.NumWorkers = max(cluster.NumWorkers,options.Workers);
            pool = parpool(cluster,options.Workers);
        end
    catch poolError
        warning('UESTC:PoolUnavailable','Parallel startup failed. Running serially. %s',poolError.message);
    end
end

if ~isempty(pool)
    fprintf('Using %d parallel workers.\n',min(options.Workers,pool.NumWorkers));
elseif ~isempty(missing)
    fprintf('Using serial execution.\n');
end
patterns = perms(1:3);
clock = tic;
for first = 1:options.BatchSize:numel(missing)
    draws = missing(first:min(first+options.BatchSize-1,numel(missing)));
    auc = nan(numel(draws),4);
    seed = settings.seed;
    if isempty(pool)
        for j = 1:numel(draws)
            auc(j,:) = one_permutation(draws(j),seed,patterns,X,folds,train);
        end
    else
        parfor (j = 1:numel(draws), options.Workers)
            auc(j,:) = one_permutation(draws(j),seed,patterns,X,folds,train);
        end
    end
    assert(all(isfinite(auc),'all'),'A permutation failed. Last complete batch preserved.');
    state.nullAUC(draws,:) = auc;
    save_checkpoint(checkpoint,state);
    finished = sum(all(isfinite(state.nullAUC(1:options.Permutations,:)),2));
    fprintf('%s  %d/%d draws saved (%.1f min this session).\n', ...
        char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')), ...
        finished,options.Permutations,toc(clock)/60);
end

null = state.nullAUC(1:options.Permutations,:);
assert(all(isfinite(null),'all'),'Unexpected nonfinite permutation AUC.');
exceedances = sum(null>=state.observed-1e-12,1);
p = (1+exceedances)/(1+options.Permutations);
[ordered,index] = sort(p(:));
q = zeros(4,1);
q(index) = min(1,flipud(cummin(flipud(ordered.*(4./(1:4)')))));
result = table(string(data.band_names(:)),state.observed(:),mean(null,1)', ...
    exceedances(:),repmat(options.Permutations,4,1),p(:),q, ...
    'VariableNames',{'Band','ObservedMacroAUC','MeanNullMacroAUC', ...
    'NullExceedances','NPermutations','P_OneSided','Q_BH_FourBands'});
writetable(result,fullfile(output,'permutation_summary.tsv'), ...
    'FileType','text','Delimiter','\t');
drawTable = array2table([(1:options.Permutations)' null], ...
    'VariableNames',{'Draw','AUC_0p083Hz','AUC_0p125Hz','AUC_LowBand','AUC_BroadBand'});
writetable(drawTable,fullfile(output,'permutation_null_auc.tsv'), ...
    'FileType','text','Delimiter','\t');
disp(result);
fprintf('Finished. Results: %s\n',output);
end

function auc = one_permutation(draw,seed,patterns,X,folds,train)
% Select one of the six label arrangements independently for each participant.
rng(seed+draw-1,'twister');
labels = reshape(patterns(randi(6,size(folds,1),1),:),[],1);
auc = full_loso(X,labels,folds,train);
end

function macro = full_loso(X,labels,folds,train)
macro = nan(1,size(X,3));
for band = 1:size(X,3)
    features = X(:,:,band);
    scores = nan(size(features,1),3);
    for subject = 1:size(folds,1)
        trainRows = train(:,subject);
        testRows = folds(subject,:);
        model = fitcecoc(features(trainRows,:),labels(trainRows), ...
            'Learners','svm','Coding','onevsone','ClassNames',1:3);
        [~,scores(testRows,:)] = predict(model,features(testRows,:));
    end
    auc = nan(1,3);
    for condition = 1:3
        [~,~,~,auc(condition)] = perfcurve(labels==condition,scores(:,condition),true);
    end
    macro(band) = mean(auc);
end
end

function save_checkpoint(path,state)
tmp = [tempname(fileparts(path)) '.mat'];
cleanup = onCleanup(@() delete_if_exists(tmp)); %#ok<NASGU>
save(tmp,'state','-v7');
[ok,message] = movefile(tmp,path,'f');
assert(ok,'Cannot update checkpoint: %s',message);
end

function value = file_sha256(path)
file = fopen(path,'rb');
assert(file~=-1,'Cannot read input: %s',path);
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
hash = java.security.MessageDigest.getInstance('SHA-256');
hash.update(fread(file,Inf,'*int8'));
value = lower(reshape(dec2hex(typecast(hash.digest(),'uint8'),2).',1,[]));
end

function cleanup = acquire_lock(path)
file = java.io.RandomAccessFile(path,'rw');
channel = file.getChannel();
try
    token = channel.tryLock();
    assert(~isempty(token),'Another run is using this output directory.');
catch errorInfo
    file.close();
    rethrow(errorInfo);
end
cleanup = onCleanup(@() release_lock(token,file));
end

function release_lock(token,file)
token.release();
file.close();
end

function delete_if_exists(path)
if isfile(path), delete(path); end
end

function yes = positive_integer(x)
yes = isnumeric(x) && isscalar(x) && isfinite(x) && x>=1 && x==fix(x);
end
