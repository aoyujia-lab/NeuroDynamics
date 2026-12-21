function result = uestc_mean_fd(P,C,recalculate,fd_confound_root,trace_cache)
% Shared motion measures for S5 and Figure 5. Plotting belongs to S5.
if nargin < 4, fd_confound_root = ''; end
if nargin < 5, trace_cache = ''; end
if isempty(fd_confound_root), fd_confound_root=getenv('STEADY_UNSTEADY_CONFOUNDS_ROOT'); end
%% Setup
% BOLD detrending is independent of the FD motion control.
out=fullfile(P.results.input_revision,'mean_FD_supplement');
cache=fullfile(out,'FD_PSD_results.mat');
band_names={'0.01–0.04 Hz','0.083 Hz','0.125 Hz','0.0625–0.25 Hz'};
band_stems={'low','0p083','0p125','broad'};
pairs=nchoosek(1:3,2);
%% Analysis
if ~isfolder(out), mkdir(out); end
if recalculate || ~isfile(cache)
if ~isempty(trace_cache)
    % Reuse only the aligned FD traces, never the cached tests or spectra.
    raw=load(trace_cache,'fd','conditions','subject_names','paths','C');
    fd=raw.fd; conditions=raw.conditions; subject_names=raw.subject_names;
    paths=raw.paths; C=raw.C;
    assert(isequal(size(fd),[C.data.nTR numel(subject_names) 3]) && all(isfinite(fd),'all'));
else
subjects=dir(fullfile(P.data.roisignals,'sub-*'));
subjects=subjects([subjects.isdir]);
subjects=uestc_cohort(subjects,C);
subject_names={subjects.name};
conditions={'Rest','Steady','Unsteady'};
fd=nan(C.data.nTR,numel(subjects),numel(conditions));
paths=cell(numel(subjects),numel(conditions));
for s=1:numel(subjects)
    for c=1:numel(conditions)
        session=sprintf('ses-%d',c);
        source=load(fullfile(P.data.roisignals,subject_names{s},session,'roisignals.mat'),'PSC');
        volumes=double(source.PSC.original_volume_indices);
        assert(numel(volumes)==C.data.nTR && all(diff(volumes)==1));
        if ~isempty(fd_confound_root)
            folder=fullfile(fd_confound_root,subject_names{s},session,'func');
        else
            folder=fileparts(source.PSC.source_bold_file);
        end
        matches=dir(fullfile(folder,'*confounds_timeseries.tsv'));
        assert(numel(matches)==1,'Expected one confounds TSV for %s %s in %s.',subject_names{s},session,folder);
        paths{s,c}=fullfile(matches.folder,matches.name);
        T=readtable(paths{s,c},'FileType','text','Delimiter','\t','TreatAsMissing','n/a');
        assert(isnumeric(T.framewise_displacement) && height(T)>=volumes(end), ...
            'FD column or volume alignment error in %s.',paths{s,c});
        fd(:,s,c)=T.framewise_displacement(volumes);
        assert(all(isfinite(fd(:,s,c))) && all(fd(:,s,c)>=0), ...
            'Invalid FD within retained volumes for %s %s.',subject_names{s},session);
    end
end


end
%% Absolute periodogram and paired band comparisons
n=numel(subject_names);
% Compute spectra per participant before taking the group mean.
[power,freq]=periodogram(reshape(fd,C.data.nTR,[]),[],C.psd.nfft,C.data.FS);
keep=find(freq>=C.psd.freq_range(1) & freq<=C.psd.freq_range(2));
keep(end)=[];
freq=freq(keep);
power=reshape(power(keep,:),numel(freq),n,numel(conditions));
[~,peak083]=min(abs(freq-1/12));
[~,peak125]=min(abs(freq-1/8));
bands={find(freq>=C.ple.low_range(1) & freq<=C.ple.low_range(2)), ...
    peak083-1:peak083+1,peak125-1:peak125+1, ...
    find(freq>=C.ple.high_range(1) & freq<=C.ple.high_range(2))};
band_power=nan(n,numel(conditions),numel(bands));
for b=1:numel(bands)
    band_power(:,:,b)=squeeze(mean(power(bands{b},:,:),1));
end
subject_rows={};
mean_fd=squeeze(mean(fd,1));
for s=1:n
    for c=1:numel(conditions)
        subject_rows(end+1,:)={subject_names{s},conditions{c},size(fd,1),mean_fd(s,c), ...
            band_power(s,c,1),band_power(s,c,2),band_power(s,c,3),band_power(s,c,4)};
    end
end
subject_table=cell2table(subject_rows,'VariableNames',{'Subject','Condition','nVolumes','MeanFD_mm', ...
    'PSD_Low','PSD_083','PSD_125','PSD_Broad'});
writetable(subject_table,fullfile(out,'FD_subject_values.tsv'),'FileType','text','Delimiter','\t');
save(cache,'freq','power','band_power','fd','mean_fd', ...
    'subject_names','conditions','bands','paths','C','-v7');

else
    load(cache,'freq','power','band_power','conditions','bands','C');
end
n=size(power,2);
rows={};
for b=1:numel(bands)
    for pair=1:size(pairs,1)
        i=pairs(pair,1); j=pairs(pair,2);
        d=band_power(:,j,b)-band_power(:,i,b);
        A=paired_resampling(d',10000,1);
        stream=RandStream('mt19937ar','Seed',1);
        draw=randi(stream,n,n,10000);
        boot=d(draw);
        dz_ci=prctile(mean(boot,1)./std(boot,0,1),[2.5 97.5]);
        f=freq(bands{b});
        rows(end+1,:)={band_names{b},f(1),f(end),numel(f),conditions{i},conditions{j},n, ...
            mean(band_power(:,i,b)),mean(band_power(:,j,b)),A.estimate,A.ci(1),A.ci(2), ...
            A.dz,dz_ci(1),dz_ci(2),A.t,n-1,A.p_perm};
    end
end
stats=cell2table(rows,'VariableNames',{'Band','FirstCenter_Hz','LastCenter_Hz','nBins', ...
    'Reference','Comparison','nSubjects','MeanReference','MeanComparison','MeanDifference', ...
    'CI_low','CI_high','Cohen_dz','dz_CI_low','dz_CI_high','Paired_t','df','p_permutation'});
stats.q = spm_P_FDR(stats.p_permutation);
writetable(stats,fullfile(out,'FD_band_statistics.tsv'),'FileType','text','Delimiter','\t');
inference_revision='bootstrap_signflip_20261120';
save(cache,'stats','inference_revision','-append');
result.config = C;
result.freq = freq;
result.power = power;
result.band_power = band_power;
result.conditions = conditions;
result.stats = stats;
result.band_names = band_names;
result.band_stems = band_stems;
result.pairs = pairs;
end
