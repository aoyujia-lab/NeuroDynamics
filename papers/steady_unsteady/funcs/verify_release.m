function verify_release(options)
% Check entry points and S20 without fitting models or writing output.
% Pass both archives to verify all S20 results against simulation outputs.
arguments
    options.ControlResults (1,1) string = ""
    options.RandomResults (1,1) string = ""
end
paper = fileparts(fileparts(mfilename('fullpath')));
previousPath = path;
restore = onCleanup(@()path(previousPath));
addpath(paper);
setup_paths();
for i = 1:7
    folder = "figure"+i;
    files = dir(fullfile(paper,folder,'*.m'));
    names = folder+["_main","_supplement"];
    assert(isequal(sort(string({files.name})),names+".m"),'Unexpected entries in %s.',folder);
    for name = names
        assert(strcmp(which(name),fullfile(paper,folder,name+".m")),'Check path for %s.',name);
    end
end
for name = ["preprocess_hznu","hznu_prepare","hznu_design","hznu_controls", ...
        "figure2_replication","figure3_hznu_matched","hznu_hrf_inputs", ...
        "figure5_identity_inputs","figure5_replication_result","hznu_sinusoid","hznu_auc", ...
        "figure2_hznu_source","figure3_hznu_source","figure4_hznu_source","figure5_hznu_source", ...
        "figureS2_coherence","figureS2_hznu_runs","figure7_rest_stability","figure7_spatial_agreement"]
    assert(startsWith(which(name),[paper filesep]),'Missing or shadowed function: %s',name);
end
assert(isfile(fullfile(paper,'figure5','inputs','zju_predictions.tsv')));
[T,sites,P] = figure7_supplement(Section="s20",Plot=false);
assert(height(T)==16 && height(sites)==1980 && height(P)==40);
fprintf('Checked 14 figure entries, HZNU dependencies and the S20 workbook.\n');
if options.ControlResults~="" || options.RandomResults~=""
    [A,locations,B] = figure7_supplement(Section="s20",Plot=false, ...
        ControlResults=options.ControlResults,RandomResults=options.RandomResults);
    assert(isequal(sites,locations) && isequal(T(:,[1:3 27]),A(:,[1:3 27])) ...
        && isequal(P(:,1:2),B(:,1:2)),'S20 labels or site assignments differ.');
    delta = max(abs(T{:,4:26}-A{:,4:26}),[],'all');
    delta = max(delta,max(abs(P{:,3:5}-B{:,3:5}),[],'all'));
    assert(delta<1e-19,'S20 archive mismatch. Maximum absolute error %.3g BOLD^2.',delta);
    fprintf('S20 archive verified. Maximum absolute difference %.3g BOLD^2.\n',delta);
end
end
