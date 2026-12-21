function hznu_controls(C,doPlot)
% Pair each task with the same participant's rest scan.
A=load(fullfile(C.out,'spectra.mat'));
out=fullfile(C.out,'controls');
if ~isfolder(out), mkdir(out); end
[hz,source]=motion(C,A.pairs);
z=cell(29,2);
names=strings(29,2);
for j=1:2
    conditions=["REST","TASK"];
    cond=conditions(j);
    s=dir(fullfile(C.zju,cond+"_DATA",'*'));
    s=s([s.isdir] & ~ismember({s.name},{'.','..'}));
    assert(numel(s)==29);
    for i=1:29
        names(i,j)=s(i).name;
        files=dir(fullfile(C.zju,cond+"*",'RealignParameter',s(i).name,'FD_Power*txt'));
        assert(isscalar(files));
        z{i,j}=readmatrix(fullfile(files.folder,files.name));
        assert(isvector(z{i,j}) && all(isfinite(z{i,j})) && numel(z{i,j})<=512);
    end
end
assert(isequal(names(:,1),names(:,2)));
rows={}; subjects={}; curves={};
for key=["PPG","RESP","HZNU","ZJU"]
    phys=ismember(key,["PPG","RESP"]);
    modes="demeaned";
    if ~phys, modes=["raw","demeaned"]; end
    for mode=modes
        tr=1; nfft=2048; target=1/58; bins=21:1021;
        mask=A.pairs; scans=hz;
        if key=="ZJU"
            tr=2; nfft=512; target=.05; bins=11:255;
            mask=true(29,1); scans=z;
        end
        peak=round(target*tr*nfft)+1+(-1:1);
        for r=1:size(mask,2)
            ids=find(mask(:,r)); n=numel(ids);
            Y=zeros(n,nfft/2+1,2); V=zeros(n,2);
            for k=1:n
                i=ids(k);
                for j=1:2
                    col=1+(j-1)*r;
                    src="waveform";
                    if phys
                        p=A.spectra{i,col}(:,1+(key=="RESP"));
                    else
                        x=scans{i,col};
                        if key=="HZNU", src=source(i,col); end
                        if isempty(x)
                            % Offline fallback is explicit and never used for curves.
                            assert(r>1 && j==2 && key=="HZNU");
                            V(k,j)=archived_fd(C,i,r,mode);
                            continue
                        end
                        if mode=="demeaned", x=x-mean(x); end
                        p=periodogram(x(:),[],nfft,1/tr);
                    end
                    V(k,j)=mean(p(peak));
                    Y(k,:,j)=p;
                end
                subjects(end+1,:)={key,mode,r,i,V(k,1),V(k,2),src};
            end
            d=V(:,2)-V(:,1);
            if ~exist('W','var') || size(W,2)~=n
                [W,signs]=figure5_resample_design(n,10000,1);
                W=W/n;
            end
            p=(1+sum(abs(signs*d)>=abs(sum(d))-1e-12))/10001;
            ci=linear_ci(W*d);
            family=key+"_"+mode;
            if phys, family="physiology"; end
            rows(end+1,:)={key,mode,r,n,target,mean(V(:,1)),mean(V(:,2)),mean(d),ci(1),ci(2),mean(d)/std(d),p,family};
            if r==1 && (phys || mode=="raw")
                f=(bins-1)/(tr*nfft);
                for j=1:2
                    y=Y(:,bins,j);
                    bounds=linear_ci(W*y);
                    curves(end+1,:)={key,j,f,mean(y),bounds};
                end
                if doPlot, control_panel(out,key,f,curves(end-1:end,:),V,W,target); end
            end
        end
    end
end
T=cell2table(rows,'VariableNames',split('signal method run n Hz rest task difference low95 high95 dz p family'));
T.q=nan(height(T),1);
for fam=unique(T.family)'
    use=T.family==fam;
    [p,ix]=sort(T.p(use)); m=numel(p);
    q=flipud(cummin(flipud(p.*m./(1:m)')));
    idx=find(use); T.q(idx(ix))=min(q,1);
end
U=cell2table(subjects,'VariableNames',split('signal method run subject rest task task_source'));
writetable(T,fullfile(out,'statistics.csv'));
writetable(U,fullfile(out,'pairs.csv'));
% Compact six-run table for the motion/physiology supplement.
summary=table((1:6)',sum(A.pairs,1)','VariableNames',{'Run','n'});
for key=["HZNU","PPG","RESP"]
    sub=T(T.signal==key & (key~="HZNU" | T.method=="raw"),:);
    assert(isequal(summary.Run,sub.run) && isequal(summary.n,sub.n));
    label=key;
    if key=="HZNU", label="FD"; end
    summary.(label+"_difference")=sub.difference;
    summary.(label+"_p")=sub.p;
    summary.(label+"_q")=sub.q;
end
writetable(summary,fullfile(out,'HZNU_runs.csv'));
save(fullfile(out,'Run1_spectra.mat'),'curves');
end

function [hz,source]=motion(C,pairs)
hz=cell(25,7); source=strings(25,7);
for i=find(any(pairs,2))'
    for j=[1 find(pairs(i,:))+1]
        ses=sprintf('ses-%d',j);
        rel=fullfile('confounds','HZNU',sprintf('sub-Subject%02d',i),ses,'confounds.tsv');
        files=dir(fullfile(C.bids,sprintf('sub-Subject%d',i),ses,'func','*confounds_timeseries.tsv'));
        assert(numel(files)<=1);
        if isempty(files)
            file=fullfile(C.data,'Results','HZNU_physio_20261216',rel);
            if ~isfile(file)
                source(i,j)="archived band PSD";
                continue
            end
            source(i,j)="cached confounds";
        else
            file=fullfile(files.folder,files.name);
            source(i,j)="BIDS";
        end
        t=readtable(file,'FileType','text','Delimiter','\t','TreatAsMissing','n/a');
        if ~isempty(files), t=t(11:end,:); end
        t=t(:,{'framewise_displacement','std_dvars'});
        x=t.framewise_displacement;
        assert(numel(x)==350+824*(j>1) && all(isfinite(x)&x>=0));
        hz{i,j}=x;
        dst=fullfile(C.out,rel);
        if ~isfolder(fileparts(dst)), mkdir(fileparts(dst)); end
        writetable(t,dst,'FileType','text','Delimiter','\t');
    end
end
if any(source=="archived band PSD",'all')
    warning('Offline HZNU confounds. Using archived per-subject FD band PSD for %d tasks. See pairs.csv.',nnz(source=="archived band PSD"));
end
end

function v=archived_fd(C,i,r,mode)
t=readtable(fullfile(C.data,'Results','HZNU_physio_20261216','S15C_task_only','FD_combined','FD_pairs.csv'),'TextType','string');
v=t.taskPSD(t.site=="HZNU" & t.method==mode & t.run==r & t.id==i);
assert(isscalar(v) && isfinite(v));
end

function control_panel(out,key,f,curves,V,W,target)
fig=figure('Visible','off','Color','w','Position',[40 40 840 265]);
guard=onCleanup(@()close(fig));
colors=[.42 .46 .50;.18 .36 .80];
units='mm^2/Hz';
if ismember(key,["PPG","RESP"]), units='a.u.^2/Hz'; end
ax=axes(fig,'Position',[.10 .22 .48 .67]); hold(ax,'on');
for j=1:2
    b=curves{j,5};
    fill([f fliplr(f)],[b(1,:) fliplr(b(2,:))],colors(j,:),'FaceAlpha',.15,'EdgeColor','none');
    h(j)=plot(f,curves{j,4},'Color',colors(j,:));
end
set(ax,'XScale','log','YScale','log','XLim',f([1 end]));
xline(target,':'); xlabel('Frequency (Hz)'); ylabel(['PSD (' units ')']);
label="Run 1"; if key=="ZJU", label="Task"; end
legend(h,["Rest",label],'Box','off'); title(key);
ax=axes(fig,'Position',[.75 .22 .21 .67]); hold(ax,'on');
x=(1:2)+linspace(-.08,.08,size(V,1))';
plot(x',V','Color',[.8 .83 .86]);
ci=linear_ci(W*V);
for j=1:2
    scatter(x(:,j),V(:,j),15,colors(j,:),'filled');
    plot([j j],ci(:,j),'k-'); plot(j,mean(V(:,j)),'kd','MarkerFaceColor','k');
end
set(ax,'YScale','log','XLim',[.6 2.4],'XTick',1:2,'XTickLabel',["Rest",label]);
title(sprintf('%.4g Hz   n = %d',target,size(V,1)));
exportgraphics(fig,fullfile(out,key+".png"),'Resolution',300);
end


