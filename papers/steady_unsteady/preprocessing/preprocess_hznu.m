function C = preprocess_hznu(stage,opts)
% Prepare physiology-adjusted PSC for Figures 2-5. Figure entries call
% the default mode, which reuses a prepared cohort when available.
arguments
    stage (1,1) string {mustBeMember(stage,["ensure","native","prepare","verify"])} = "ensure"
    opts.Data string = ""
    opts.Bids string = ""
    opts.Zju string = ""
    opts.Atlas string = ""
    opts.Workbench string = ""
    opts.PSC string = ""
    opts.Output string = ""
    opts.Subjects double = 1:25
    opts.Sessions double = 1:7
end
oldpath=path;
cleanup=onCleanup(@()path(oldpath));
paper = fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();
opts.Data = location(opts.Data,"DATA_ROOT",fullfile(paper,'data'));
opts.Bids = location(opts.Bids,"CONFOUNDS_ROOT",fullfile(opts.Data,'BIDS_derivative'));
opts.Zju = location(opts.Zju,"ZJU_ROOT",fullfile(opts.Data,'Song_data'));
opts.Atlas = location(opts.Atlas,"ATLAS_ROOT",fullfile(opts.Data,'atlas'));
opts.Workbench = location(opts.Workbench,"WB_COMMAND","wb_command");
C.data=opts.Data; C.bids=opts.Bids; C.zju=opts.Zju;
C.atlas=opts.Atlas; C.wb=opts.Workbench;
C.out=location(opts.Output,"HZNU_ROOT","");
if C.out=="", C.out=fullfile(C.data,'Results','HZNU_MATLAB'); end
C.paired=fullfile(C.out,'paired','HZNU');
C.complete=fullfile(C.out,'complete','HZNU');
C.psc=opts.PSC;
if C.psc==""
    base=fullfile(C.data,'Results','roisignals0322_PSC','figure2_raw_and_ple','replication_roi_psc');
    C.psc=fullfile(location("","REPLICATION_PSC_ROOT",base),'HZNU');
    if isfile(fullfile(C.out,'native_complete.mat')), C.psc=fullfile(C.out,'psc','HZNU'); end
end
assert(isfolder(C.data),'Set Data or STEADY_UNSTEADY_DATA_ROOT to the study directory.');
for name=["CIFTI","SPM","GRAMM"]
    folder=getenv("STEADY_UNSTEADY_"+name+"_ROOT");
    if isfolder(folder), addpath(folder); end
end
switch stage
    case "native"
        hznu_native(C,opts.Subjects,opts.Sessions);
        return
    case "verify"
        hznu_verify(C);
        return
end
if stage=="prepare" || ~isfile(fullfile(C.out,'spectra.mat'))
    assert(isfolder(C.psc) && isfolder(fullfile(C.data,'Hangzhou_LongITI')), ...
        'Supply HZNU PSC and physiology files or set STEADY_UNSTEADY_HZNU_ROOT to the prepared folder.');
    hznu_prepare(C);
end
% Check the membership of both sets, including every required session.
S = load(fullfile(C.out,'spectra.mat'),'pairs');
assert(isequal(size(S.pairs),[25 6]) && isequal(sum(S.pairs),[24 24 24 24 23 20]), ...
    'Unexpected HZNU scan availability. Check qc.csv.');
check_cohort(C.paired,find(S.pairs(:,1)),2);
check_cohort(C.complete,find(all(S.pairs,2)),7);
end

function check_cohort(folder,ids,nSessions)
subjects = dir(fullfile(folder,'sub-*'));
expected = compose("sub-Subject%02d",ids);
assert(isequal(sort(string({subjects.name})'),sort(expected)), ...
    'HZNU participant list does not match the QC record in %s.',folder);
for session = 1:nSessions
    files = fullfile(folder,expected,"ses-"+session,"roisignals.mat");
    assert(all(isfile(files)),'Incomplete HZNU session %d in %s.',session,folder);
end
end

function value = location(value,key,fallback)
if value==""
    value=string(project_location("STEADY_UNSTEADY_"+key,fallback));
end
end
