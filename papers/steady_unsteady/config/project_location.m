function value = project_location(variable, fallback)
% Resolve an explicit environment override or a portable default.
value = getenv(variable);
if isempty(value), value = fallback; end
end
