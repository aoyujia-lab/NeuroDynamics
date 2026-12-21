function R = uestc_additive(P, C, panels, recalculate, do_plot, supplement)

%% Setup
out=fullfile(P.results.revision,'additive_null_supplement','absolute_figure3_recorded_onsets');
if ~exist(out,'dir'), mkdir(out); end
result_file=fullfile(out,'additive_null_results.mat');

% Real Rest + canonical HRF task response, evaluated on absolute PSD.
N.n_simulations=200;
N.seed=20261026;
N.power_scale='linear_psd';
N.task_gain=1;                  % Canonical GLM coefficients from real Task.
N.n_permutations=C.stats.n_perm;
N.permutation_seed=1;
N.cluster_forming_alpha=.05;
N.cluster_alpha=.05;
conditions={'Rest','Steady','Unsteady'};

%% Analysis: real Rest noise and HRF-convolved task signals
design=build_hrf_comparison_designs(P,C);
if ~recalculate && isfile(result_file)
    cached=load(result_file,'R');
    recalculate=~same_hrf_design(cached.R.design,design) || ~isfield(cached.R,'low_difference');
end
if recalculate || ~isfile(result_file)
    subjects=dir(fullfile(P.data.roisignals,'sub*'));
    subjects=subjects([subjects.isdir]); subjects=uestc_cohort(subjects,C);
    nSub=numel(subjects);
    f=(0:C.psd.nfft/2)'*C.data.FS/C.psd.nfft;
    keep=find(f>=C.psd.freq_range(1) & f<=C.psd.freq_range(2)); keep(end)=[];
    f=f(keep); df=C.data.FS/C.psd.nfft;
    [~,p083]=min(abs(f-1/12)); [~,p125]=min(abs(f-1/8));
    bands={p083-1:p083+1,p125-1:p125+1, ...
        find(f>=C.ple.low_range(1) & f<=C.ple.low_range(2)), ...
        find(f>=C.ple.high_range(1) & f<=C.ple.high_range(2))};
    band_names={'0.083 Hz','0.125 Hz','0.01-0.04 Hz','0.0625-0.25 Hz'};
    R.config=C; R.settings=N; R.source_data=P.data.roisignals;
    R.subjects={subjects.name}; R.freq=f; R.bands=bands; R.band_names=band_names;
    R.conditions=conditions; R.design=design;

    for isub=1:nSub
        for ic=1:3
            S=load(fullfile(P.data.roisignals,subjects(isub).name,sprintf('ses-%d',ic),'roisignals.mat'));
            if C.data.GSR, Y{ic}=double(S.roisignals_GSR');
            else, Y{ic}=double(S.roisignals_noGSR'); end
            if C.psd.linear_detrend, Y{ic}=detrend(Y{ic},1); end
            R.empirical.power(:,isub,ic)=summarize_psd(Y{ic},C,keep);
            R.time_variance(isub,ic,1)=mean(var(Y{ic},1,1));
        end
        rest{isub}=Y{1}; rest_fft{isub}=fft(Y{1});
        R.additive.power(:,isub,1)=R.empirical.power(:,isub,1);
        R.time_variance(isub,1,2)=R.time_variance(isub,1,1);
        for task=1:2
            X=design(task).X{1};
            task_signal=X(:,1:2);
            beta=X\Y{task+1};
            if C.psd.linear_detrend, task_signal=detrend(task_signal,1); end
            response=N.task_gain*task_signal*beta(1:2,:);
            response=response-mean(response,1); % Add modulation, not an intercept.
            evoked{isub,task}=response;
            R.beta(:,:,isub,task)=beta;
            added=rest{isub}+response;     % Background is not attenuated or rescaled.
            % Figure 3C uses the paired difference for each parcel.
            observed=periodogram(Y{task+1},[],C.psd.nfft,C.data.FS);
            predicted=periodogram(added,[],C.psd.nfft,C.data.FS);
            low=keep(bands{3});
            R.low_difference(isub,:,task)=sum(observed(low,:)-predicted(low,:),1)*df;
            R.additive.power(:,isub,task+1)=mean(predicted(keep,:),2);
            if isub==1 && task==1
                R.example=[rest{isub}(:,1),response(:,1),added(:,1)];
            end
            R.evoked_psd(:,isub,task)=summarize_psd(response,C,keep);
            R.cross_psd(:,isub,task)=R.additive.power(:,isub,task+1) ...
                -R.empirical.power(:,isub,1)-R.evoked_psd(:,isub,task);
            R.time_variance(isub,task+1,2)=mean(var(added,1,1));
        end
    end
    R.empirical=describe_spectra(R.empirical,bands,df);
    R.additive=describe_spectra(R.additive,bands,df);

    %% Repeated additive realizations: phase-randomized versions of each Rest
    % Share the random phase across ROIs at each native DFT frequency.
    % This preserves native auto/cross spectra; recompute the padded periodogram.
    % Each realization contains the same n subjects; do not pool realizations.
    rng(N.seed); native_spectrum_error=0;
    R.null=struct();
    threshold=tinv(1-N.cluster_forming_alpha/2,nSub-1);
    for isim=1:N.n_simulations
        for isub=1:nSub
            noise=phase_randomized_rest(rest_fft{isub});
            if isim==1
                old=abs(rest_fft{isub}).^2; new=abs(fft(noise)).^2;
                native_spectrum_error=max(native_spectrum_error,max(abs(new(:)-old(:)))/max(old(:)));
            end
            for ic=1:3
                y=noise;
                if ic>1, y=y+evoked{isub,ic-1}; end
                simulation.power(:,isub,ic)=summarize_psd(y,C,keep);
            end
        end
        R.null=store_realization(R.null,describe_spectra(simulation,bands,df),isim,threshold);
    end
    R.audit.native_rest_psd_relative_error=native_spectrum_error;

    %% Frequency clusters and tables
    [R.cluster,R.cluster_table]=frequency_clusters(R,N,f,conditions);
    save(result_file,'R','-v7.3');
else
    R=cached.R;
end

%% The Figure 3 control statistical tables and PLE decomposition
if ~supplement, return; end
band_stats = write_report(R,out);
ple_out=fullfile(out,'ple');
figure2_file=fullfile(P.results.revision,'figure2_raw_and_ple','figure1_uestc_raw_and_ple_results.mat');
PLE=additive_null_ple(R,figure2_file,ple_out);
if do_plot
    draw_additive_control(R,band_stats,panels,PLE);
end

end

function power=summarize_psd(y,C,keep)
p=periodogram(y,[],C.psd.nfft,C.data.FS);
power=mean(p(keep,:),2);
end

function null=store_realization(null,A,isim,threshold)
null.mean_spectrum(:,:,isim)=squeeze(mean(A.power,2));
null.t(:,:,isim)=A.t;
null.correlation(:,:,isim)=A.correlation;
null.band_correlation(:,isim)=A.band_correlation;
null.band_log_ratio(:,:,isim)=squeeze(mean(A.band_log_ratio,1));
null.band_change(:,:,isim)=squeeze(mean(A.band_change,1));
for task=1:2
    null.negative_cluster_mass(task,isim)=largest_negative_cluster(A.t(:,task),threshold);
end
end

function [cluster,T]=frequency_clusters(R,N,f,conditions)
% One maximum across both Task-Rest contrasts and signs, separately per source.
sources={'empirical','additive'};
rows=cell(0,8);
cluster=cell(2,2);
for source=1:2
    power=R.(sources{source}).power;
    maxima=zeros(N.n_permutations,2);
    for task=1:2
        [~,~,~,S]=freq_paired_t_cluster_perm(power(:,:,task+1),power(:,:,1), ...
            'nPerm',N.n_permutations,'rngSeed',N.permutation_seed, ...
            'clusterFormingAlpha',N.cluster_forming_alpha,'clusterAlpha',N.cluster_alpha);
        cluster{source,task}=S;
        maxima(:,task)=S.max_cluster_mass_null;
    end
    joint_max=max(maxima,[],2);
    for task=1:2
        S=cluster{source,task}; S.sig_joint=false(numel(f),1);
        for direction={'pos','neg'}
            field=[direction{1} '_clusters']; group=S.(field);
            for k=1:numel(group)
                p=(1+nnz(joint_max>=group(k).mass))/(N.n_permutations+1);
                group(k).p_cluster_joint=p;
                if p<N.cluster_alpha, S.sig_joint(group(k).idx)=true; end
                rows(end+1,:)={sources{source},conditions{task+1},direction{1}, ...
                    f(group(k).start_idx),f(group(k).end_idx),group(k).mass,p,p<N.cluster_alpha};
            end
            S.(field)=group;
        end
        cluster{source,task}=S;
    end
end
T=cell2table(rows,'VariableNames',{'Source','Task','Direction', ...
    'FirstCenter_Hz','LastCenter_Hz','ClusterMass','p_cluster_joint','Significant'});
end

function noise=phase_randomized_rest(F)
n=size(F,1); m=floor((n-1)/2); phase=ones(n,1);
positive=exp(2i*pi*rand(m,1)); phase(2:m+1)=positive;
phase(n-m+1:n)=conj(flipud(positive));
if mod(n,2)==0, phase(n/2+1)=2*(rand>.5)-1; end
noise=real(ifft(F.*phase));
end

function A=describe_spectra(A,bands,df)
p=A.power; n=size(p,2);
for band=1:4
    values=squeeze(sum(p(bands{band},:,:),1))*df;
    A.band(:,:,band)=values;         % Integrated power in signal units squared.
    for task=1:2
        A.band_change(:,band,task)=values(:,task+1)-values(:,1);
        A.band_log_ratio(:,band,task)=log(values(:,task+1)./values(:,1));
    end
end
for task=1:2
    d=p(:,:,task+1)-p(:,:,1);
    A.t(:,task)=mean(d,2)./(std(d,0,2)/sqrt(n));
end
for peak=1:2
    anchor=mean(p(bands{peak},:,2),1);
    A.correlation(:,peak)=corr(p(:,:,2)',anchor');
    low=mean(p(bands{3},:,2),1);
    A.band_correlation(peak,1)=corr(anchor',low');
end
end

function mass=largest_negative_cluster(t,threshold)
edges=diff([false;t < -threshold;false]); starts=find(edges==1); stops=find(edges==-1)-1;
mass=0;
for k=1:numel(starts), mass=max(mass,sum(-t(starts(k):stops(k)))); end
end

function band_stats = write_report(R,out)
writetable(R.cluster_table,fullfile(out,'frequency_clusters.tsv'),'FileType','text','Delimiter','\t');
N=R.settings; n=numel(R.subjects); rows={}; calibration={};
sources={'empirical','additive'};
pairs=[1 2; 2 3; 1 3];
for source=1:2
    A=R.(sources{source});
    for pair=1:size(pairs,1)
        for band=1:4
            reference=pairs(pair,1); condition=pairs(pair,2);
            values=A.band(:,:,band);
            linear=values(:,condition)-values(:,reference);
            d=log(values(:,condition)./values(:,reference));
            test=paired_resampling(d',N.n_permutations,1);
            L=paired_resampling(linear',N.n_permutations,1);
            ci=test.ci; p=L.p_perm;
            rows(end+1,:)={sources{source},R.conditions{reference},R.conditions{condition}, ...
                R.band_names{band},mean(linear),L.ci(1),L.ci(2), ...
                mean(d),ci(1),ci(2), ...
                nnz(linear>0),nnz(linear<0),nnz(linear==0),L.t,n-1,p};
        end
    end
end
T=cell2table(rows,'VariableNames',{'Source','Reference','Condition','Band', ...
    'MeanLinearChange','LinearCI_low','LinearCI_high','MeanLogRatio','LogCI_low','LogCI_high', ...
    'N_positive','N_negative','N_equal', ...
    'Paired_t','DF','p_signflip'});
T.q_joint = spm_P_FDR(T.p_signflip);
band_stats = T;
writetable(T,fullfile(out,'band_statistics.tsv'),'FileType','text','Delimiter','\t');

for task=1:2
    for band=1:4
        observed=mean(R.empirical.band_change(:,band,task));
        simulated=squeeze(R.null.band_change(band,task,:));
        if band==3, tail=mean(simulated<=observed); else, tail=mean(simulated>=observed); end
        bounds=prctile(simulated,[2.5 50 97.5]);
        calibration(end+1,:)={R.conditions{task+1},R.band_names{band}, ...
            observed,bounds(1),bounds(2),bounds(3),tail};
    end
    observed=largest_negative_cluster(R.empirical.t(:,task),tinv(1-N.cluster_forming_alpha/2,n-1));
    simulated=R.null.negative_cluster_mass(task,:); bounds=prctile(simulated,[2.5 50 97.5]);
    calibration(end+1,:)={R.conditions{task+1},'Largest negative cluster mass', ...
        observed,bounds(1),bounds(2),bounds(3),mean(simulated>=observed)};
end
for peak=1:2
    observed=R.empirical.band_correlation(peak);
    simulated=R.null.band_correlation(peak,:); bounds=prctile(simulated,[2.5 50 97.5]);
    calibration(end+1,:)={'Steady',['Peak-low r: ' R.band_names{peak}], ...
        observed,bounds(1),bounds(2),bounds(3),mean(simulated<=observed)};
end
T=cell2table(calibration,'VariableNames',{'Task','Metric','Empirical','NullP025','NullMedian', ...
    'NullP975','DescriptiveSimulationTailFraction'});
writetable(T,fullfile(out,'additive_calibration.tsv'),'FileType','text','Delimiter','\t');
df=R.config.data.FS/R.config.psd.nfft;
rows={};
for source=1:2
    for ic=1:3
        for isub=1:n
            A=R.(sources{source});
            rows(end+1,:)={sources{source},R.subjects{isub},R.conditions{ic},R.time_variance(isub,ic,source), ...
                sum(A.power(:,isub,ic))*df};
        end
    end
end
writetable(cell2table(rows,'VariableNames',{'Source','Subject','Condition','TimeVariance','RetainedBandPower'}), ...
    fullfile(out,'variance_and_integrated_power.tsv'),'FileType','text','Delimiter','\t');
end
