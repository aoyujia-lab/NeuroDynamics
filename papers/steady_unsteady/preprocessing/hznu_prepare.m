function hznu_prepare(C)
% Scan-level QC, original 10-TR trim, physiology regression and control spectra.
rows={}; spectra=cell(25,7);
for id=1:25
    sub=sprintf('sub-Subject%02d',id);
    raw=fullfile(C.data,'Hangzhou_LongITI',sprintf('sub-%03d',id));
    for r=0:6
        run="rest";
        if r>0, run="run"+r; end
        ses=sprintf('ses-%d',r+1);
        rel=fullfile(sub,ses,'roisignals.mat');
        p=fullfile(raw,"PPGData_"+run);
        b=fullfile(raw,"RESPData_"+run);
        status="ok";
        if r==6 && ismember(id,[5 13])
            status="original QC";
        elseif id==16 && r==1
            status="ambiguous duration";
        elseif ~isfile(p) || ~isfile(b)
            status="missing";
        end
        qc=nan(1,8);
        if status=="ok"
            M=load(fullfile(C.psc,rel));
            n=size(M.roisignals_GSR,2);
            assert(n==350+824*(r>0) && isequal(double(M.PSC.original_volume_indices(:)),(11:n+10)'));
            [X,y,qc0]=hznu_design(sscanf(fileread(p),'%f'),sscanf(fileread(b),'%f'),n);
            qc(1:6)=qc0;
            [Q,R]=qr([ones(n,1),linspace(-1,1,n)',detrend(X)./std(X,1)],0);
            assert(rcond(R)>1e-10,'Rank deficient design');
            Q=Q(:,3:end);
            M.physio_design=X;
            fields={'roisignals_GSR','roisignals_noGSR'};
            for j=1:2
                z=M.(fields{j})';
                fit=Q*(Q'*z);
                M.(fields{j})=(z-fit)';
                assert(max(abs(Q'*(z-fit)),[],'all')<1e-8);
                qc(6+j)=sum(fit.^2,'all')/sum(detrend(z).^2,'all');
            end
            spectra{id,r+1}=periodogram(y-mean(y),[],2048,1);
            dst=fullfile(C.out,'scans','HZNU',rel);
            if ~isfolder(fileparts(dst)), mkdir(fileparts(dst)); end
            save(dst,'-struct','M','-v7');
        end
        rows(end+1,:)={id,r,status,qc(1),qc(2),qc(3),qc(4),qc(5),qc(6),qc(7),qc(8)};
    end
    fprintf('HZNU %d/25\n',id);
end
T=cell2table(rows,'VariableNames',split('id run status PPG_s RESP_s HR valid_IBI max_gap_s breaths_min GSR_R2 noGSR_R2'));
writetable(T,fullfile(C.out,'qc.csv'));
valid=~cellfun(@isempty,spectra);
pairs=valid(:,1)&valid(:,2:end);
assert(isequal(sum(pairs),[24 24 24 24 23 20]),'Unexpected HZNU cohort. Check QC.');
for group=["paired","complete"]
    mask=pairs(:,1); runs=1:2;
    if group=="complete", mask=all(pairs,2); runs=1:7; end
    folder=fullfile(C.out,group,'HZNU');
    for i=find(mask)'
        for j=runs
            rel=fullfile(sprintf('sub-Subject%02d',i),sprintf('ses-%d',j),'roisignals.mat');
            dst=fullfile(folder,rel);
            if ~isfolder(fileparts(dst)), mkdir(fileparts(dst)); end
            copyfile(fullfile(C.out,'scans','HZNU',rel),dst);
        end
    end
    assert(numel(dir(fullfile(folder,'sub-*')))==nnz(mask),'Stale cohort directory');
end
save(fullfile(C.out,'spectra.mat'),'spectra','pairs');
end

