# Build the same provider wheels for source and offline Bio installations.

core_revision=76758a70c372e18b9f68a6a8f1efd8ea3da04973
source_diana_revision=7cdc6c6432713566fb211c6b7b4449242d256484

check_build_python() {
  "$1" -c '
import platform
import sys
if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("The Bio environment requires Python 3.11 on Linux x86-64.")
'
}

archive_source() {
  local checkout=$1 revision=$2 destination=$3
  shift 3
  mkdir -- "$destination"
  git -C "$checkout" archive --format=tar "$revision" -- "$@" | tar -xf - -C "$destination"
}

build_source_wheels() {
  local staging=$1 wheels=$2 python
  mkdir -p -- "$wheels"
  archive_source "$core_checkout" "$core_revision" "$staging/core" \
    LICENSE NOTICE README.md pyproject.toml src \
    apps/cli/{LICENSE,NOTICE,README.md,pyproject.toml,src} \
    apps/gui/{LICENSE,NOTICE,THIRD_PARTY_MARKDOWN.txt,pyproject.toml,src}
  archive_source "$diana_checkout" "$diana_revision" "$staging/diana" \
    LICENSE README.md pyproject.toml alphadiana extensions/bio
  archive_source "$apollo_checkout" "$apollo_revision" "$staging/apollo" \
    LICENSE README.md pyproject.toml alphaapollo

  "$build_python" -m venv "$staging/build-env"
  python="$staging/build-env/bin/python"
  "$python" -m pip --disable-pip-version-check install \
    'pip==26.1.2' 'setuptools==82.0.1' 'wheel==0.47.0'
  SOURCE_DATE_EPOCH=1700000000 PYTHONHASHSEED=0 \
    "$python" -m pip --disable-pip-version-check wheel --no-deps --no-build-isolation \
    --wheel-dir "$wheels" "$staging/core" "$staging/core/apps/cli" "$staging/core/apps/gui" \
    "$staging/diana" "$staging/diana/extensions/bio" "$staging/apollo"
}

install_node_tools() {
  local destination=$1 package
  for package in node pi; do
    mkdir -p -- "$destination/$package"
    cp -- "$kit/$package/package.json" "$kit/$package/package-lock.json" "$destination/$package/"
    npm --prefix "$destination/$package" ci --omit=dev --ignore-scripts --no-audit --no-fund
  done
}

write_source_revisions() {
  cat > "$1" <<SOURCES
alphaapollo $apollo_revision
alphacore $core_revision
alphadiana $diana_revision
SOURCES
}
