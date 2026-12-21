function hznu_native(C,ids,sessions)
% Reconstruct the original HZNU vertex regression from fMRIPrep fsLR CIFTI.
assert(isfolder(C.bids),'Missing BIDS derivatives: %s',C.bids);
W=glasser_parcel_weights(char(C.atlas),char(C.wb));
H=params_hznu();
for id=ids(:)'
    for j=sessions(:)'
        ses=sprintf('ses-%d',j);
        sub=sprintf('sub-Subject%02d',id);
        folder=fullfile(C.bids,sprintf('sub-Subject%d',id),ses,'func');
        files=dir(fullfile(folder,'*space-fsLR_den-91k*_bold_dilate.dtseries.nii'));
        if isempty(files)
            raw=one(folder,'*space-fsLR_den-91k*_bold.dtseries.nii');
            cache=fullfile(C.out,'dilated',sub,ses);
            if ~isfolder(cache), mkdir(cache); end
            bold=fullfile(cache,'bold_dilate.dtseries.nii');
            surface=fullfile(C.atlas,'Glasser_Template','Q1-Q6_RelatedParcellation210.%s.midthickness_MSMAll_2_d41_WRN_DeDrift.32k_fs_LR.surf.gii');
            cmd=sprintf('"%s" -cifti-dilate "%s" COLUMN 18 18 "%s" -left-surface "%s" -right-surface "%s"', ...
                C.wb,raw,bold,replace(surface,'%s','L'),replace(surface,'%s','R'));
            [status,msg]=system(cmd);
            assert(status==0,'%s',msg);
        else
            assert(isscalar(files),'Ambiguous CIFTI in %s',folder);
            bold=fullfile(folder,files.name);
        end
        B=cifti_read(char(bold),'wbcmd',char(C.wb));
        T=readtable(one(folder,'*confounds_timeseries.tsv'),'FileType','text','Delimiter','\t','TreatAsMissing','n/a');
        n=size(B.cdata,2);
        [S,baseline]=hznu_vertex_regression(B.cdata,T,W);
        clear B
        write_scan(C.out,'native',sub,ses,S);
        A=scale_roi_psc(S,baseline,11:n,H.nfft,1/H.TR,H.fit_range);
        A.PSC.source_bold_file=bold;
        write_scan(C.out,'psc',sub,ses,A);
        fprintf('%s %s processed\n',sub,ses);
    end
end
if isequal(sort(ids(:)),(1:25)') && isequal(sort(sessions(:)),(1:7)')
    save(fullfile(C.out,'native_complete.mat'),'ids','sessions');
end
end

function path=one(folder,pattern)
files=dir(fullfile(folder,pattern));
assert(isscalar(files),'Expected one %s in %s',pattern,folder);
path=fullfile(folder,files.name);
end

function write_scan(out,kind,sub,ses,S)
dest=fullfile(out,kind,'HZNU',sub,ses);
if ~isfolder(dest), mkdir(dest); end
save(fullfile(dest,'roisignals.mat'),'-struct','S','-v7');
end


