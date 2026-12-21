function HZ = hznu_hrf_residual(P, recalculate, expected_n)
if nargin<3, expected_n=20; end
C=params_main();
H = params_hznu_hrf();
H.data_dir=fullfile(P.data.replication_roi_psc,'HZNU');
out=fullfile(P.results.revision,'figure3_hznu_hrf_task_band');
if ~isfolder(out), mkdir(out); end

cache = fullfile(out,'HZNU_HRF_results_nfft2048.mat');
if ~recalculate && isfile(cache)
    HZ = load(cache,'R','freq','subjects','H','keys');
    recalculate = ~isfield(HZ.H,'power_scale');
end
if ~recalculate && exist('HZ','var')
    current = dir(fullfile(H.data_dir,'sub-*'));
    assert(numel(HZ.subjects)==expected_n && ...
        isequal(string(HZ.subjects(:)),string({current.name})'), ...
        'Cached HRF participant list differs from the prepared HZNU cohort.');
    saved = HZ.H;
    assert(isequal(saved.nfft,H.nfft) && isequal(saved.peak_bounds,H.peak_bounds) && ...
        isequal(saved.linear_detrend,H.linear_detrend) && isequal(saved.sessions,H.sessions), ...
        'HZNU HRF cache does not match the analysis. Recalculate %s.',cache);
    eligible=hznu_run_eligibility(H,HZ.subjects,H.sessions);
    if ~isfield(saved,'inference_revision') || ~strcmp(saved.inference_revision,'per_map_roi_reml_v4') || ...
            ~isfield(HZ.R,'eligible') || ~isequal([HZ.R.eligible],eligible)
        saved.run_qc_exclusions=H.run_qc_exclusions;
        [R,H]=resample_hznu_hrf(HZ.R,saved,HZ.subjects,HZ.keys,out);
        save(cache,'R','H','-append');
        HZ.R=R; HZ.H=H;
    end
    return
end
%% Fit the canonical and flexible designs to each matched pair
subjects=dir(fullfile(H.data_dir,'sub-*'));
subjects=subjects([subjects.isdir]);
subjects={subjects.name};
n=numel(subjects);
nROI=H.nROI;
assert(n==expected_n,'Unexpected HZNU HRF cohort size');
methods={'Canonical HRF','Flexible HRF'};
band_keys={'low_off_task','task_0p0172','broad'};
keys=[strcat('residual_PSD_',band_keys),{'PLE_background','PLE_exponent'},strcat('deviation_',band_keys)];
f=(0:H.nfft/2)'/(H.TR*H.nfft);
keep=f>=H.fit_range(1) & f<=H.fit_range(2);
freq=f(keep);
task=freq>=H.peak_bounds(1) & freq<=H.peak_bounds(2);
mask=[freq>=C.ple.low_range(1) & freq<=C.ple.low_range(2) & ~task, ...
      task,freq>=C.ple.high_range(1) & freq<=C.ple.high_range(2)];
reference=exp(mean(log(freq(~task))));
x=log(freq/reference);
df=1/(H.TR*H.nfft);
H.power_scale='linear_psd';

bf=struct('dt',H.hrf_dt,'T',1,'name','hrf (with time and dispersion derivatives)');
bf=spm_get_bf(bf);
canonical=spm_hrf(H.hrf_dt);
bf.bf(:,1)=canonical/max(canonical);
T=hznu_events(H);
rest_signals=cellfun(@(name)load_scan(H,name,'ses-1'),subjects,'UniformOutput',false);
% Rest and task retain their full recorded lengths.
timing_table=table();
eligible=hznu_run_eligibility(H,subjects,H.sessions);

for run=1:numel(H.sessions)
    states={sprintf('Rest(R%d)',run),sprintf('Run %d',run)};
    beta=zeros(nROI,n,2);
    before=zeros(nROI,n,3);
    brain_spectra=zeros(numel(freq),n,2,3,2);
    brain_metrics=zeros(8,n,2,2);
    roi_metrics=zeros(nROI,n,2,8,2);
    timing=cell(n,13);
    designs=cell(n,1);
    onsets_seconds=cell(n,1);
    for i=1:n
        name=subjects{i};
        rest=rest_signals{i};
        task_signal=load_scan(H,name,H.sessions{run});
        n_task=size(task_signal,1);
        [regressors,onset,ready,source,recorded_events]=hznu_event_design(H,T,name,run,n_task,bf.bf);
        designs{i}=[regressors ones(size(regressors,1),1)];
        onsets_seconds{i}=onset;
        vif=diag(inv(corrcoef(regressors)));
        timing(i,:)={run,name,source,ready,onset(1),onset(end),recorded_events,numel(onset), ...
            nnz(onset<size(rest,1)*H.TR),size(rest,1),n_task,vif(1),cond(zscore(regressors))};

        original=task_signal;
        if H.linear_detrend, original=detrend(original,1); end
        assert(size(original,1)<=H.nfft,'NFFT is shorter than the HZNU task scan.');
        density=periodogram(original,[],H.nfft,1/H.TR);
        before(:,i,:)=reshape(band_mean(density(keep,:),mask)',nROI,1,3);
        signals={rest,task_signal};
        columns={[1 4],1:4};
        for m=1:2
            for s=1:2
                Y=signals{s};
                X=designs{i}(1:size(Y,1),columns{m});
                if H.linear_detrend, X=[X linspace(-1,1,size(Y,1))']; end
                assert(rank(X)==size(X,2),'Rank-deficient HRF design: %s',name);
                coef=X\Y;
                if s==2, beta(:,i,m)=coef(1,:)'; end
                e=Y-X*coef;
                density=periodogram(e-mean(e,1),[],H.nfft,1/H.TR);
                density=density(keep,:);
                [v,bg,dev]=spectral_metrics(mean(density,2),mask,x,~task,df);
                brain_spectra(:,i,s,:,m)=reshape([mean(density,2) bg dev],numel(freq),1,1,3);
                brain_metrics(:,i,s,m)=v;
                v=spectral_metrics(density,mask,x,~task,df);
                roi_metrics(:,i,s,:,m)=reshape(v',nROI,1,1,numel(keys));
            end
        end
    end

    timing=cell2table(timing,'VariableNames',{'Run','Subject','TimingSource','Eprime_Ready_RTTime_ms','First_Onset_s', ...
        'Last_Onset_s','Logged_events','Modeled_events','Events_in_Rest_design','Rest_samples','Run_samples', ...
        'Flexible_canonical_VIF','Flexible_standardized_condition_number'});
    timing.Eligible=eligible(:,run);
    timing_table=[timing_table;timing];
    R(run)=struct('states',{states},'designs',{designs},'onsets_seconds',{onsets_seconds}, ...
        'beta',beta,'before',before,'brain_spectra',brain_spectra,'brain_metrics',brain_metrics, ...
        'roi_metrics',roi_metrics,'act_map',nan(nROI,2),'corr_map',nan(nROI,2),'plot_q',ones(8,2));
    fprintf('HZNU Run %d: %d eligible participants\n',run,nnz(eligible(:,run)));
end

writetable(timing_table,fullfile(out,'event_timing_audit.tsv'),'FileType','text','Delimiter','\t');
[R,H]=resample_hznu_hrf(R,H,subjects,keys,out);
save(cache,'R','subjects','methods','keys','freq','mask','reference','H','-v7.3');
HZ=load(cache,'R','freq','subjects','H','keys');
end

%% Analysis helpers
function Y=load_scan(H,subject,session)
file=fullfile(H.data_dir,subject,session,'roisignals.mat');
data=load(file,H.signal_field,'PSC');
assert(strcmp(data.PSC.signal_units,'%BOLD'),'Expected PSC data in %s.',file);
Y=double(data.(H.signal_field)');
assert(size(Y,2)==H.nROI && all(isfinite(Y),'all'));
end

function means=band_mean(density,masks)
means=zeros(size(masks,2),size(density,2));
for b=1:size(masks,2)
    means(b,:)=mean(density(masks(:,b),:),1);
end
end

function [values,bg,dev]=spectral_metrics(density,masks,x,fit,df)
assert(all(density>0,'all'));
[bg,amplitude,exponent]=fit_linear_power_law(density,x,fit);
dev=density-bg;
observed=double(masks)'*density*df;
deviation=double(masks)'*dev*df;
values=[observed;amplitude;exponent;deviation];
end
