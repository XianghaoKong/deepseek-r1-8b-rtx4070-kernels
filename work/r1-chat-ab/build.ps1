$ErrorActionPreference='Stop'
$dir=$PSScriptRoot
. "$dir\..\r1-qk\env.ps1"
$bin=New-Item -ItemType Directory -Path "$dir\bin" -Force
Get-ChildItem "$dir\..\r1-qk\bin" -Filter '*.dll' -File | Copy-Item -Destination $bin -Force
$root="$base\llama.cpp"
$flags=@('/nologo','/EHsc','/std:c++17','/O2','/MD','/utf-8','/bigobj','/DNDEBUG','/DCPPHTTPLIB_TCP_NODELAY=1','/DCPPHTTPLIB_LISTEN_BACKLOG=512','/DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576','/DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768')
& cl.exe @flags "/I$root\include" "/I$root\ggml\include" "/I$root\vendor" "/I$root\vendor\cpp-httplib" "$dir\chat.cpp" "/Fo$dir\chat.obj" "/Fe$bin\chat.exe" /link "$buildDir\src\llama.lib" "$buildDir\ggml\src\ggml.lib" "$buildDir\ggml\src\ggml-base.lib" "$buildDir\vendor\cpp-httplib\cpp-httplib.lib" "$dir\..\r1-qk\qk-cuda.lib" ws2_32.lib crypt32.lib advapi32.lib
if($LASTEXITCODE){throw 'Chat runner compilation failed'}
