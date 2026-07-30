function result = getf(structure, field, default)
    if isfield(structure,'fg')
        result = structure.(field);   
    else
        result = default;
    end
end
