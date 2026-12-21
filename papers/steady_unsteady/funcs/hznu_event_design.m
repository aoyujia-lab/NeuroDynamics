function [design,onset,ready,source,recorded_events] = hznu_event_design(H,T,subject,run,n,basis)
% Use retained-scan seconds directly when the processed events are available.
if ismember('onset_retained_s',T.Properties.VariableNames)
    rows=string(T.subject)==string(subject) & T.run==run;
    onset=sort(T.onset_retained_s(rows));
    ready=NaN;
    source='Retained event table';
else
    logs=fullfile(fileparts(H.behavior_file),'Eprime_Data');
    id=sscanf(subject,'sub-Subject%d');
    [onset,ready,source]=task_onsets(logs,T,run,id,H.onset_shift_seconds);
end
recorded_events=numel(onset);
assert(recorded_events==20 && all(onset>=0),'Check HZNU task events.');
onset=onset(onset<(n-1)*H.TR);
design=event_regressors(onset,basis,n,H);
end

function [onsets,ready,source]=task_onsets(root,behavior,run,id,shift)
experiment=sprintf('000_Run%d',run);
files=dir(fullfile(root,'**',sprintf('%s-%03d-*.txt',experiment,id)));
if numel(files)==1
    [onsets,ready]=read_eprime_events(files);
    source='E-Prime log';
else
    rows=behavior.Subject==id & strcmp(behavior.ExperimentName,experiment);
    expected_onsets=sort(behavior.Slide1_OnsetTime(rows));
    expected_start=unique(behavior.ready_RTTime(rows));
    assert(numel(expected_onsets)==20 && isscalar(expected_start), ...
        'No unique timing in workbook for Run %d, subject %d.',run,id);
    candidates=dir(fullfile(root,'**',[experiment '-*.txt']));
    matches=false(size(candidates));
    for k=1:numel(candidates)
        [candidate,start]=read_eprime_events(candidates(k));
        matches(k)=start==expected_start && isequal(candidate(:),expected_onsets);
    end
    assert(nnz(matches)==1,'No unique log match for Run %d, subject %d.',run,id);
    [onsets,ready]=read_eprime_events(candidates(matches));
    source='E-Prime log matched to workbook';
end
onsets=(onsets-ready)/1000+shift;
end

function [onsets,ready]=read_eprime_events(file)
fid=fopen(fullfile(file.folder,file.name),'r');
bytes=fread(fid,Inf,'*uint8')';
fclose(fid);
if isequal(bytes(1:2),uint8([255 254]))
    txt=native2unicode(bytes(3:end),'UTF-16LE');
elseif isequal(bytes(1:2),uint8([254 255]))
    txt=native2unicode(bytes(3:end),'UTF-16BE');
else
    txt=char(bytes);
end
token=regexp(txt,'(?m)^\s*ready\.RTTime:\s*(\d+)','tokens');
press=regexp(txt,'(?m)^\s*ready\.RESP:\s*s\s*$','match');
assert(numel(token)==1 && numel(press)==1,'Missing start key in %s.',file.name);
ready=str2double(token{1}{1});
events=regexp(txt,'(?m)^\s*Slide1\.OnsetTime:\s*(\d+)','tokens');
onsets=cellfun(@(x)str2double(x{1}),events);
assert(issorted(onsets) && all(diff(onsets)>0));
end

function design=event_regressors(onsets,basis,n,H)
time=(0:H.hrf_dt:(n-1)*H.TR)';
pulse=zeros(size(time));
for onset=onsets(:)'
    pulse(time>=onset & time<onset+H.stimulus_duration)=1;
end
design=zeros(n,size(basis,2));
for b=1:size(basis,2)
    y=conv(pulse,basis(:,b));
    design(:,b)=y(1:round(H.TR/H.hrf_dt):numel(time));
end
end
