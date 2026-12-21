function [labels,brain,roi] = replication_measures(S)
labels = {'background','exponent'};
brain = {S.brain.background_level,S.brain.ple};
roi = {S.roi.background_level,S.roi.ple};
for field = {'absolute','deviation'}
    for b = 1:numel(S.brain.band)
        labels{end+1} = [field{1} '_' S.brain.band(b).label];
        brain{end+1} = S.brain.band(b).(field{1});
        roi{end+1} = S.roi.band(b).(field{1});
    end
end
end
