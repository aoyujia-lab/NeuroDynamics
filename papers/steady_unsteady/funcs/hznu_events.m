function T = hznu_events(H)
% Either an aligned event table or the original E-Prime workbook and logs.
file=getenv('STEADY_UNSTEADY_HZNU_EVENTS');
if isempty(file)
    T=readtable(H.behavior_file,'Sheet','Untitled');
else
    T=readtable(file,'FileType','text','Delimiter','\t','TextType','string');
end
end
