function [S,f,peak] = hznu_matched_additive(P,out)
% S12 and S13C use the pooled time-domain prediction, one spectrum per participant.
H=params_hznu_hrf();
events=hznu_events(H);
folder=fullfile(P.data.replication_roi_psc,'HZNU');
subjects=dir(fullfile(folder,'sub-*'));
n=numel(subjects);
assert(n==20 && H.TR==1 && H.nfft==2048 && all(hznu_run_eligibility(H,subjects,H.sessions),'all'));
h=spm_hrf(H.hrf_dt);
f=(0:H.nfft/2)'/H.nfft;
keep=f>=H.fit_range(1) & f<=H.fit_range(2);
f=f(keep); df=f(2)-f(1);
peak=f>=H.peak_bounds(1) & f<=H.peak_bounds(2);

assert(nnz(peak)==3);
starts=[1 413 825];
labels=["First","Middle","Last","Pooled"];
% Rest, time-domain model, observed task, evoked response alone.
psd=zeros(numel(f),n,4,3);
audit=zeros(n*6*3,9);
for i=1:n
    name=subjects(i).name;
    scan=@(s) load(fullfile(folder,name,s,'roisignals.mat'),'roisignals_GSR');
    a=scan('ses-1');
    rest=detrend(double(a.roisignals_GSR'),1);
    assert(isequal(size(rest),[350 360]));
    base=spectrum(rest,H,keep);
    for r=1:6
        a=scan(H.sessions{r});
        task=double(a.roisignals_GSR');
        assert(isequal(size(task),[1174 360]));
        [x,onset]=hznu_event_design(H,events,name,r,1174,h/max(h));
        assert(numel(onset)==20);
        beta=[x ones(1174,1) linspace(-1,1,1174)']\task;
        response=x*beta(1,:);
        for w=1:3
            ix=starts(w)+(0:349);
            ev=detrend(response(ix,:),1);
            y=detrend(task(ix,:),1);
            v=[base spectrum(rest+ev,H,keep) spectrum(y,H,keep) spectrum(ev,H,keep)];
            psd(:,i,:,w)=psd(:,i,:,w)+reshape(v,[],1,4)/6;
            count=nnz(onset>=ix(1)-1 & onset<ix(end));
            audit((i-1)*18+(r-1)*3+w,:)=[i r w ix(1) count sum(v(peak,:),1)*df];
        end
    end
    fprintf('Matched HZNU: %d/%d\n',i,n);
end
assert(all(isfinite(psd),'all'));
psd(:,:,:,4)=mean(psd,4);
if nargin<2, S=psd(:,:,1:3,4); return; end
% Refit the background after averaging spectra within each participant.
stats=table(); powers=table();
for w=1:4
    S=psd(:,:,1:3,w);
    [T,~]=additive_statistics(S,f,peak,peak,"0.0172","HZNU");
    T.Window=repmat(labels(w),height(T),1);
    stats=[stats;T]; %#ok<AGROW>
    v=squeeze(sum(psd(peak,:,:,w),1))*df;
    cross=v(:,2)-v(:,1)-v(:,4);
    powers=[powers;table((1:n)',repmat(labels(w),n,1),repmat("0.0172",n,1), ...
        v(:,1),v(:,2),v(:,3),v(:,4),cross,'VariableNames', ...
        {'Participant','Window','Band','Rest','Model','Task','Evoked','CrossTerm'})]; %#ok<AGROW>
end
S=psd(:,:,1:3,4);
stats.BHq=nan(height(stats),1);
for family=unique(stats.Family)'
    for pooled=[true false]
        use=stats.Family==family & ((stats.Window=="Pooled")==pooled);
        stats.BHq(use)=spm_P_FDR(stats.P(use));
    end
end
if ~isfolder(out), mkdir(out); end
A=array2table(audit,'VariableNames',{'Participant','Run','Position','StartTR','Onsets', ...
    'PeakRest','PeakModel','PeakTask','PeakEvoked'});
writetable(A,fullfile(out,'segments.tsv'),'FileType','text','Delimiter','\t');
writetable(stats,fullfile(out,'statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(powers,fullfile(out,'powers.tsv'),'FileType','text','Delimiter','\t');
save(fullfile(out,'spectra.mat'),'psd','labels','f','peak','starts');
hznu_matched_check(out);
end

function v=spectrum(y,H,keep)
v=mean(periodogram(y,[],H.nfft,1/H.TR),2);
v=v(keep);
end
