function [Q,S,power] = figure7_supplement(options)
% Figure 7 supplementary panels, S20 controls or Note 1 stability.
% Section="s20" returns contrasts, random sites and condition-level power.
% Pass both archives to rebuild S20, or neither to verify the workbook.
arguments
    options.Section (1,1) string {mustBeMember(options.Section,["panels","stability","s20"])} = "panels"
    options.JointResults (1,1) string = ""
    options.ControlResults (1,1) string = ""
    options.RandomResults (1,1) string = ""
    options.OutputDirectory (1,1) string = ""
    options.Plot (1,1) logical = true
end
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup_paths();
power = table();
switch options.Section
    case "stability"
        Q = figure7_rest_stability(OutputDirectory=options.OutputDirectory);
        S = struct();
    case "s20"
        [Q,S,power] = figure7_s20(options.ControlResults,options.RandomResults, ...
            options.OutputDirectory,options.Plot);
    case "panels"
        [Q,S] = figure7_main(JointResults=options.JointResults, ...
            ControlResults=options.ControlResults,Plot=options.Plot,Section="supplement");
        control = "";
        if options.RandomResults~="", control = options.ControlResults; end
        out = options.OutputDirectory;
        if out=="" && options.Plot
            P = project_paths();
            out = fullfile(P.results.panels,"Figure7","Supplement","S20");
        end
        [S.S20,S.RandomSites,power] = figure7_s20(control,options.RandomResults,out,options.Plot);
end
end
