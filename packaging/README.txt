InferVK 0.4.0 - release package
===============================

This package is self-contained: launchers, executables, the web UI and these notes
all live here. Nothing is loaded from a source tree or a build directory.

Windows                         Linux / macOS
-------                         --------------
infervk.cmd                     ./infervk          unified CLI: image, lm, audio, server
start-server.cmd                ./start-server.sh  start the web UI in the background
stop-server.cmd                 ./stop-server.sh   unload models and stop the server

Quick start
-----------
  infervk.cmd -m <model-folder> "a lighthouse at dusk, oil painting"
  infervk.cmd lm --help
  infervk.cmd audio --help
  start-server.cmd                 opens http://127.0.0.1:7500/

Layout
------
  bin/                     executables
  webui/                   browser interface, loaded by start-server
  share/infervk/shaders/   GLSL sources and precompiled SPIR-V
  output/                  generated images (created on first server start)

Shaders need no manual setup. The executables discover share/infervk/shaders/
relative to bin/, and when a precompiled kernel is missing they compile it from
the bundled GLSL sources into the per-user cache (%APPDATA%\InferVK\shaders on
Windows, ~/.cache/infervk/shaders on Linux). That fallback needs glslc or
glslangValidator from the Vulkan SDK, or a path set through INFERVK_GLSLC.

The HTTP API has no authentication. The server launchers enable LAN access, so
only use them on a trusted network. Generated images carry a visible watermark
by default; pass --no-watermark to the image command to disable it. Three styles
are available: --wm-style shadow (default), invert or frame; the web UI has the
same selector in the watermark card. See the "Terms" dialog in the web UI for
watermark, copyright and AI-image safety terms.

Licensed under AGPL-3.0-only; see LICENSE. Vendored volk is MIT-licensed.

中文快速说明
------------
本发行包自带启动脚本、可执行文件、WebUI 和着色器，不依赖源码或 build 目录。
Windows 下双击 start-server.cmd 启动服务并自动打开浏览器；stop-server.cmd
停止服务。命令行统一入口是 infervk.cmd，例如：

  infervk.cmd -m <模型目录> "一只在雨里的猫"
  infervk.cmd lm --help
  infervk.cmd audio --help

生成图片默认带水印，加 --no-watermark 可关闭。水印有阴影（默认）、反色、相机条
三档，命令行用 --wm-style 切换，WebUI 的「水印」卡片里也可选。水印、版权与 AI
图像安全条款见 WebUI 中的“使用条款”。HTTP 服务无鉴权，请勿在不信任的网络使用。
