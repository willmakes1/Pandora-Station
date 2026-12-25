get_filename_component(name "${FILE}" NAME)
get_filename_component(dir "${FILE}" DIRECTORY)
file(SHA256 "${FILE}" digest)
file(WRITE "${dir}/manifest.json" "{\"files\":{\"${name}\":\"${digest}\"}}\n")
