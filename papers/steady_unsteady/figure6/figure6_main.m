function S = figure6_main(options)
% Run or load the isolated Jansen-Rit node simulation, export statistics,
% and render Figure 6 or its supplementary panels.
arguments
    options.Recalculate (1,1) logical = false
    options.SimulationFile (1,1) string = ""
    options.Plot (1,1) logical = true
    options.Section (1,1) string {mustBeMember(options.Section,["main","supplement","all"])} = "main"
end
%% Setup
paper = fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();
[P,C] = figure_setup();

%% Analysis
cache = options.SimulationFile;
if cache == ""
    cache = fullfile(P.results.root,'figure5_low_input','single_node_low_input_results.mat');
end
tables = fullfile(P.results.figure_data,'Figure6');
S = run_figure6_results(C,cache,tables,options.Recalculate,options.Section~="main");

%% Visualization
if options.Plot
    if options.Section == "all"
        draw_figure6(S,P.results.panels,"main");
        draw_figure6(S,P.results.panels,"supplement");
    else
        draw_figure6(S,P.results.panels,options.Section);
    end
end
end

function S = run_figure6_results(C,file,tables,recalculate,include_unsteady)
% Produce the single source of simulated values and statistics for Figure 6.
cache_folder = fileparts(file);
if ~isempty(cache_folder) && ~isfolder(cache_folder), mkdir(cache_folder); end
main = fullfile(tables,'Main');
supplement = fullfile(tables,'Supplement');
if ~isfolder(main), mkdir(main); end
if ~isfolder(supplement), mkdir(supplement); end
if ~recalculate && isfile(file)
    data = load(file,'R');
    R = data.R;
end
if ~exist('R','var') || ~isfield(R,'design_revision') || R.design_revision~=4
    R = simulate_single_node(C,file);
end
if include_unsteady && ~isfield(R,'unsteady_gain_index')
    R = simulate_single_node(C,file,R);
end
have_unsteady = isfield(R,'unsteady_gain_index');
assert(isequal(R.level,(0:10)'/20) && R.reference_amplitude==.25, ...
    'The manuscript uses reference amplitude 0.25 and sweep 0–0.5.');
n = numel(R.settings.seeds);
df = n-1;
critical = sqrt(df*(1/betaincinv(.05,df/2,.5)-1)/n);
condition = ["Rest","Steady","Unsteady"];
reference = find(R.level==R.reference_amplitude);
spectra = reshape(R.spectra(:,reference,:,:),n,3,[]);
S.frequency = R.freq;
S.spectrum = estimate(spectra,critical);
S.level = R.level;
S.reference_amplitude = R.reference_amplitude;
rest = R.curve_index(1,1);
assert(all(R.curve_index(:,1)==rest) && R.cases(rest,9)==0, ...
    'Input-amplitude responses require one zero-input Rest baseline.');
base = R.band_power(:,rest,:);
for k = 2:3
    S.power(k) = estimate(R.band_power(:,R.curve_index(:,k),:)-base,critical);
end
for p = 1:8
    indices = squeeze(R.gain_index(p,:,:));
    v = reshape(R.band_power(:,indices(:),:),n,size(indices,1),size(indices,2),[]);
    for b = 1:3
        S.joint(p,b,1) = estimate(v(:,:,:,b)-v(:,:,1,b),critical);
    end
    if have_unsteady
        indices = squeeze(R.unsteady_gain_index(p,:,:));
        v = reshape(R.band_power(:,indices(:),:),n,size(indices,1),size(indices,2),[]);
        for b = 1:3
            S.joint(p,b,2) = estimate(v(:,:,:,b)-v(:,:,1,b),critical);
        end
    end
end
S.gain = S.joint(:,2:3,1);
S.parameter_names = string(R.settings.parameter_names);
S.band_names = string(R.band_names);

[task,f] = ndgrid(condition,R.freq);
writetable(table(task(:),f(:),S.spectrum.mean(:),S.spectrum.low(:),S.spectrum.high(:), ...
    'VariableNames',{'Condition','Frequency_Hz','Mean_PSD','CI95_low','CI95_high'}), ...
    fullfile(main,'reference_spectra.tsv'),'FileType','text','Delimiter','\t');
[amp,band] = ndgrid(R.level,string(R.band_names));
T = table();
for k = 2:3
    q = S.power(k);
    T = [T;table(repmat(condition(k),numel(amp),1),amp(:),band(:),q.mean(:),q.low(:),q.high(:))]; %#ok<AGROW>
end
T.Properties.VariableNames = {'Condition','Amplitude','Band','Power_change','CI95_low','CI95_high'};
writetable(T,fullfile(main,'input_amplitude_statistics.tsv'),'FileType','text','Delimiter','\t');
T = table();
for p = 1:8
    [gain,amp] = ndgrid(R.gain_values(p,:),R.level);
    [relative,~] = ndgrid(linspace(-20,20,13),R.level);
    for b = 1:2
        q = S.gain(p,b);
        T = [T;table(repmat(string(R.settings.parameter_names{p}),numel(gain),1), ...
            repmat(string(R.band_names{b+1}),numel(gain),1),gain(:),relative(:),amp(:),q.mean(:),q.low(:),q.high(:))]; %#ok<AGROW>
    end
end
T.Properties.VariableNames = {'Parameter','Band','Gain','Gain_change_percent','Amplitude','Power_change','CI95_low','CI95_high'};
writetable(T,fullfile(main,'joint_gain_statistics.tsv'),'FileType','text','Delimiter','\t');
T = table();
for k = 1:size(S.joint,3)
    for p = 1:8
        [gain,amp] = ndgrid(R.gain_values(p,:),R.level);
        [relative,~] = ndgrid(linspace(-20,20,13),R.level);
        for b = 1:3
            q = S.joint(p,b,k);
            T = [T;table(repmat(condition(k+1),numel(amp),1), ...
                repmat(string(R.settings.parameter_names{p}),numel(amp),1), ...
                repmat(string(R.band_names{b}),numel(amp),1),gain(:),relative(:),amp(:), ...
                q.mean(:),q.low(:),q.high(:))]; %#ok<AGROW>
        end
    end
end
T.Properties.VariableNames = {'Condition','Parameter','Band','Gain','Gain_change_percent', ...
    'Amplitude','Power_change','CI95_low','CI95_high'};
writetable(T,fullfile(supplement,'joint_task_sweep_statistics.tsv'),'FileType','text','Delimiter','\t');
end

function Q = estimate(x,critical)
Q.mean = squeeze(mean(x,1));
half = squeeze(std(x,0,1)*critical);
Q.low = Q.mean-half;
Q.high = Q.mean+half;
end

function R = simulate_single_node(C,result_file,existing)
% Simulate reference spectra and gain sweeps over the manuscript input grid.
C.jr.stim = .25;
F.parameter_names = {'a_vel','b_vel','A','B','C1','C2','C3','C4'};
F.seeds = 1:20;
F.input_levels = (0:10)/20;
F.batch_size = 84;

F.pulse_width = 1;
F.stimulus_frequencies = [1/12 1/8];
F.steady_intervals = 1./F.stimulus_frequencies;
F.stream_offsets = [0 2];


F.remove_temporal_mean = true;
F.balloon_trim_sec = 60;
F.balloon = struct('taus',.65,'tauf',.41,'tauo',.98,'nu',40.3,'r0',25, ...
    'alpha',.32,'epsilon',.5,'E0',.4,'TE',.04,'V0',.04);

base = cellfun(@(name) C.jr.(name),F.parameter_names);
nLevel = numel(F.input_levels);
curve = zeros(nLevel,3);
gain_grid = zeros(8,13,nLevel);
conditions = 2;
if nargin==3, conditions = [2 3]; end
requested = zeros(nLevel*3+numel(gain_grid)*numel(conditions),10);
row = 0;
for level = 1:nLevel
    for condition = 1:3
        row = row+1;
        amplitude = F.input_levels(level)*(condition>1);
        requested(row,:) = [base amplitude max(1,condition*(amplitude>0))];
        curve(level,condition) = row;
    end
end
for condition = conditions
    for p = 1:8
        R.gain_values(p,:) = base(p)*linspace(.8,1.2,13);
        for v = 1:13
            gains = base;
            gains(p) = R.gain_values(p,v);
            for level = 1:nLevel
                row = row+1;
                amplitude = F.input_levels(level);
                requested(row,:) = [gains amplitude 1+(condition-1)*(amplitude>0)];
                gain_grid(p,v,level) = row;
            end
        end
    end
    if condition==2, steady_grid = gain_grid; end
end
[R.cases,~,mapping] = uniquetol(requested,1e-12,'ByRows',true,'DataScale',1);
R.curve_index = reshape(mapping(curve),size(curve));
R.gain_index = reshape(mapping(steady_grid),size(steady_grid));
if nargin==3, R.unsteady_gain_index = reshape(mapping(gain_grid),size(gain_grid)); end
R.level = F.input_levels(:);
R.reference_amplitude = C.jr.stim;
R.design_revision = 4;
R.config = C;
R.settings = F;

% Matched noise and two simultaneously delivered stimulus streams
nFull=floor((C.jr.teq+C.jr.tmax)/C.jr.dt); nSeed=numel(F.seeds);
nBurn=round(C.jr.teq/C.jr.dt);
noise=zeros(nFull-1,nSeed);
pulses=zeros(nFull,3*nSeed,'uint8');  % 0, 1 or 2 active streams; overlaps add.
% Same relative event times as Figure 7, after Balloon stabilization.
events=readmatrix(fullfile(fileparts(fileparts(mfilename('fullpath'))),'figure7','network','unsteady_events.csv'));
elapsed=round((events(:,1)-events(1,1))/1000,1);
task={elapsed(events(:,2)==6)',elapsed(events(:,2)==9)'};
assert(isequal(cellfun(@numel,task),[50 75]) && all(elapsed>=0 & elapsed<=C.jr.tmax-F.balloon_trim_sec-F.pulse_width));
for iseed=1:nSeed
    rng(F.seeds(iseed),'twister'); noise(:,iseed)=randn(nFull-1,1);
    for input_stream=1:2
        interval=F.steady_intervals(input_stream); offset=F.stream_offsets(input_stream);
        onsets={[],offset:interval:C.jr.tmax-F.pulse_width,F.balloon_trim_sec+task{input_stream}};
        for condition=1:3
            column=(condition-1)*nSeed+iseed;
            for onset=onsets{condition}
                first=nBurn+round(onset/C.jr.dt)+1;
                last=min(nFull,first+round(F.pulse_width/C.jr.dt)-1);
                pulses(first:last,column)=pulses(first:last,column)+uint8(1);
            end
            R.onsets{iseed,condition,input_stream}=onsets{condition};
        end
    end
end

% Absolute PSD and integrated power
frequency=(0:C.psd.nfft/2)'*C.data.FS/C.psd.nfft;
keep=find(frequency>=C.psd.freq_range(1) & frequency<=C.psd.freq_range(2)); keep(end)=[];
R.freq=frequency(keep); R.df=C.data.FS/C.psd.nfft;
[~,peak083]=min(abs(R.freq-F.stimulus_frequencies(1)));
[~,peak125]=min(abs(R.freq-F.stimulus_frequencies(2)));
low_edges = round([.01 .04]/R.df)*R.df;
R.bands={find(R.freq>=low_edges(1) & R.freq<=low_edges(2)), ...
    peak083-1:peak083+1,peak125-1:peak125+1};
R.band_names={'0.01–0.04 Hz','0.083 Hz','0.125 Hz'};
nCase = size(R.cases,1);
R.band_power = zeros(nSeed,nCase,3);
reference_cases = unique(R.curve_index(:),'stable');
spectra = zeros(nSeed,numel(reference_cases),numel(keep));
pending = 1:nCase;
if nargin==3
    assert(isequaln(existing.config.jr,C.jr) && isequaln(existing.settings,F), ...
        'The Figure 6 cache uses different model or sweep settings.');
    assert(isequal(existing.freq,R.freq) && isequal(existing.df,R.df) && ...
        isequal(existing.config.data.TR,C.data.TR) && ...
        all(cellfun(@(a,b) isequal(a(:),b(:)),existing.bands,R.bands)), ...
        'The Figure 6 cache uses different sampling or frequency bands.');
    [reused,old_index] = ismembertol(R.cases,existing.cases,1e-12, ...
        'ByRows',true,'DataScale',1);
    R.band_power(:,reused,:) = existing.band_power(:,old_index(reused),:);
    pending = find(~reused);
    assert(all(R.cases(pending,10)==3),'Only new Unsteady cases should require simulation.');
    R.settings = existing.settings;
    checkpoint_file = fullfile(fileparts(result_file),'unsteady_empirical_checkpoint.mat');
    checkpoint = struct('cases',R.cases,'settings',F,'model',C.jr,'timing',{R.onsets}, ...
        'frequency',R.freq,'bands',{R.bands},'completed',reused,'band_power',R.band_power);
    if isfile(checkpoint_file)
        saved = load(checkpoint_file,'checkpoint');
        keys = {'cases','settings','model','timing','frequency','bands'};
        assert(all(cellfun(@(k) isequaln(checkpoint.(k),saved.checkpoint.(k)),keys)), ...
            'The Unsteady sweep checkpoint does not match this simulation.');
        checkpoint = saved.checkpoint;
        assert(all(checkpoint.completed(reused)) && ...
            isequal(R.band_power(:,reused,:),checkpoint.band_power(:,reused,:)), ...
            'The Unsteady sweep checkpoint does not match the completed Figure 6 cases.');
        R.band_power = checkpoint.band_power;
        pending = find(~checkpoint.completed);
    end
    fprintf('Unsteady sweep: %d/%d new configurations available; %d pending.\n', ...
        nnz(~reused)-numel(pending),nnz(~reused),numel(pending));
end
nBatch=ceil(numel(pending)/F.batch_size);
workers = 0;
if exist('gcp','file')==2
    pool = gcp('nocreate');
    if ~isempty(pool), workers = pool.NumWorkers; end
end
case_batches = cell(nBatch,1);
for batch=1:nBatch
    case_batches{batch} = pending((batch-1)*F.batch_size+1:min(batch*F.batch_size,numel(pending)));
end
cases = R.cases;
batch_group = max(1,workers);
for first = 1:batch_group:nBatch
    group = case_batches(first:min(first+batch_group-1,nBatch));
    results = cell(size(group));
    parfor (j=1:numel(group),workers)
        indices = group{j}; timer = tic;
        bold = single_node_batch(C,F,cases(indices,:),pulses,noise);
        assert(isreal(bold) && all(isfinite(bold),'all'),'Invalid Figure 6 simulation.');
        results{j} = bold;
        fprintf('Figure 6 batch %d/%d: %d cases x %d seeds, %.1f s\n', ...
            first+j-1,nBatch,numel(indices),nSeed,toc(timer));
    end
    for j = 1:numel(group)
        indices = group{j}; bold = results{j};
        density = periodogram(bold-mean(bold,1),[],C.psd.nfft,C.data.FS);
        density = reshape(density(keep,:),numel(keep),numel(indices),nSeed);
        [saved, ref_index] = ismember(indices,reference_cases);
        spectra(:,ref_index(saved),:) = permute(density(:,saved,:),[3 2 1]);
        for band = 1:3
            R.band_power(:,indices,band) = permute(sum(density(R.bands{band},:,:),1)*R.df,[3 2 1]);
        end
    end
    if nargin==3
        checkpoint.completed(vertcat(group{:})) = true;
        checkpoint.band_power = R.band_power;
        temporary = [tempname(fileparts(result_file)) '.mat'];
        save(temporary,'checkpoint');
        assert(movefile(temporary,checkpoint_file,'f'),'Could not save the Unsteady sweep checkpoint.');
        fprintf('Unsteady sweep: checkpoint saved for %d/%d new configurations.\n', ...
            nnz(checkpoint.completed & ~reused),nnz(~reused));
    end
end
if nargin==3
    R.spectra = existing.spectra;
else
    [~, remap] = ismember(R.curve_index,reference_cases);
    R.spectra = reshape(spectra(:,remap(:),:),nSeed,nLevel,3,numel(keep));
end
temporary = [tempname(fileparts(result_file)) '.mat'];
save(temporary,'R','-v7.3');
assert(movefile(temporary,result_file,'f'),'Could not save the Figure 6 simulation.');
end

function bold=single_node_batch(C,F,cases,pulses,noise)
% Vectorized single-node version of jansenrit_Euler_network(1,...).
% Columns of cases: a,b,A,B,C1,C2,C3,C4,input amplitude,input protocol.
% Cases vary fastest, then seeds. Every case receives the same noise per seed.
% pulses contains the number of active streams (0, 1 or 2); overlaps add.
% M=1 loses its diagonal in the original function: there is no long-range
% input. x3 has no feedback into this isolated node and need not be stored.
% Neural and Balloon equations, Euler dt and both 60-s trims are unchanged.
nCase=size(cases,1); nSeed=numel(F.seeds);
J=repmat(cases,nSeed,1); n=size(J,1);
seed_index=repelem(1:nSeed,nCase);
input_index=(J(:,10)'-1)*nSeed+seed_index;
a=J(:,1)'; b=J(:,2)'; A=J(:,3)'; B=J(:,4)';
C1=C.jr.C*J(:,5)'; C2=C.jr.C*J(:,6)';
C3=C.jr.C*J(:,7)'; C4=C.jr.C*J(:,8)'; amplitude=J(:,9)';
dt=C.jr.dt; nBurn=round(C.jr.teq/dt); nCrop=round(F.balloon_trim_sec/dt);
nFull=floor((C.jr.teq+C.jr.tmax)/dt); ds=round(C.data.TR/dt);
sample_indices=nBurn+nCrop+1:ds:nFull;
bold=zeros(numel(sample_indices),n);
x0=.131*ones(1,n); x1=.171*ones(1,n); x2=.343*ones(1,n);
v0=3.07*ones(1,n); v1=2.96*ones(1,n); v2=25.36*ones(1,n);
s=.1*ones(1,n); flow=ones(1,n); volume=ones(1,n); deoxy=ones(1,n);
H=F.balloon;
k1=4.3*H.nu*H.E0*H.TE; k2=H.epsilon*H.r0*H.E0*H.TE; k3=1-H.epsilon;
sample=0;
for step=1:nFull
    firing=2*C.jr.e0./(1+exp(C.jr.r0*(C.jr.v0-(C2.*x1-C4.*x2))));
    if step>nBurn
        if step>=sample_indices(1) && mod(step-sample_indices(1),ds)==0
            sample=sample+1;
            bold(sample,:)=H.V0*(k1*(1-deoxy)+k2*(1-deoxy./volume)+k3*(1-volume));
        end
        % Balloon is initialized after the neural burn-in, as in the old code.
        if step<nFull
            dsig=firing-s/H.taus-(flow-1)/H.tauf;
            dvolume=(flow-volume.^(1/H.alpha))/H.tauo;
            ddeoxy=(flow.*(1-(1-H.E0).^(1./flow))/H.E0 ...
                -deoxy.*volume.^(1/H.alpha-1))/H.tauo;
            flow=flow+dt*s; s=s+dt*dsig;
            volume=volume+dt*dvolume; deoxy=deoxy+dt*ddeoxy;
        end
    end
    if step<nFull
        u=amplitude.*double(pulses(step,input_index));
        perturbation=C.jr.sigma*noise(step,seed_index);
        excitatory=2*C.jr.e0./(1+exp(C.jr.r1*(C.jr.v0-(C1.*x0-C.jr.C*C.jr.beta*x2))));
        inhibitory=2*C.jr.e0./(1+exp(C.jr.r2*(C.jr.v0-C3.*x0)));
        dv0=A.*a.*firing-2*a.*v0-a.^2.*x0;
        dv1=A.*a.*(C.jr.p+perturbation+u+excitatory)-2*a.*v1-a.^2.*x1;
        dv2=B.*b.*inhibitory-2*b.*v2-b.^2.*x2;
        x0=x0+dt*v0; x1=x1+dt*v1; x2=x2+dt*v2;
        v0=v0+dt*dv0; v1=v1+dt*dv1; v2=v2+dt*dv2;
    end
end
end
