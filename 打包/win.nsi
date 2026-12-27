; Windows 安装程序。由 打包/win.py 调用，变量从命令行传进来
Unicode true
ManifestDPIAware true
ManifestSupportedOS all
RequestExecutionLevel user                                             ; 只装给当前用户，不需要管理员权限
SetCompress off                                                        ; 内容已经压缩过
!include MUI2.nsh
!include LogicLib.nsh
!include x64.nsh
!include WinVer.nsh
!include FileFunc.nsh
!addplugindir /x86-unicode "${PLUGIN}"

Name "${NAME}"
OutFile "${OUT}"
InstallDir "$LOCALAPPDATA\Programs\${EXE}"
InstallDirRegKey HKCU "Software\${EXE}" "InstallDir"
BrandingText "${NAME} ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${NAME}"
VIAddVersionKey "FileDescription" "${NAME} 安装程序"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "计算由 OpenFOAM、CalculiX、Gmsh 完成"
!define UNKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\${EXE}"

!define MUI_ICON "${ICON}"
!define MUI_UNICON "${ICON}"
!define MUI_ABORTWARNING
!define MUI_DIRECTORYPAGE_TEXT_TOP "软件自带全部求解器，不需要另外安装，也不需要管理员权限。装好后占用约 ${GB} GB。"
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE dirLeave
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TITLE "安装完成"
!define MUI_FINISHPAGE_TEXT "桌面和开始菜单里有“${NAME}”。第一次打开时会请你填写大模型的接口地址和密钥。"
!define MUI_FINISHPAGE_RUN "$INSTDIR\${EXE}.exe"
!define MUI_FINISHPAGE_RUN_TEXT "现在打开"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

; 软件开着时程序文件被占用，写不进去
!macro closed un
Function ${un}closed
  again:
  ${If} ${FileExists} "$INSTDIR\${EXE}.exe"
    ClearErrors
    FileOpen $0 "$INSTDIR\${EXE}.exe" a
    ${If} ${Errors}
      MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "${NAME} 正在运行。请先退出，再点“重试”。" /SD IDCANCEL IDRETRY again
      SetErrorLevel 3
      Quit
    ${EndIf}
    FileClose $0
  ${EndIf}
FunctionEnd
!macroend
!insertmacro closed ""
!insertmacro closed "un."

; 只删软件自己的文件：万一装在已有别的文件的文件夹里，不能动别人的东西
!macro wipe
  !include "${LIST}"                                                 ; 打包时按实际文件生成
!macroend

Function .onInit
  ${IfNot} ${RunningX64}
  ${OrIfNot} ${AtLeastWin10}
    MessageBox MB_OK|MB_ICONSTOP "需要 64 位的 Windows 10 或 Windows 11。" /SD IDOK
    SetErrorLevel 2
    Quit
  ${EndIf}
FunctionEnd

; 选了一个已经有别的文件的文件夹时，装到它里面新建的文件夹，免得和别人的同名文件混在一起
Function ownFolder
  ${IfNot} ${FileExists} "$INSTDIR\${EXE}.exe"
    ${DirState} "$INSTDIR" $0
    ${If} $0 = 1
      StrCpy $INSTDIR "$INSTDIR\${EXE}"
    ${EndIf}
  ${EndIf}
FunctionEnd

Function dirLeave
  Call ownFolder
  StrLen $0 "$INSTDIR"
  ${If} $0 > 80                                                       ; Windows 的完整路径不能超过 259 个字符
    MessageBox MB_OK|MB_ICONEXCLAMATION "这个位置的路径太长，请换一个短一点的，例如 D:\${EXE}。"
    Abort
  ${EndIf}
  ClearErrors
  CreateDirectory "$INSTDIR"
  FileOpen $0 "$INSTDIR\.test" w
  ${If} ${Errors}
    MessageBox MB_OK|MB_ICONEXCLAMATION "这个位置不能写入，请换一个文件夹。"
    Abort
  ${EndIf}
  FileClose $0
  Delete "$INSTDIR\.test"
FunctionEnd

Section "main"
  AddSize ${SIZE}
  Call ownFolder
  Call closed
  DetailPrint "正在准备…"
  !insertmacro wipe
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"
  File "/oname=app.7z" "${PACK}"
  SetOutPath "$INSTDIR"
  Nsis7z::ExtractWithDetails "$PLUGINSDIR\app.7z" "正在安装 %s"
  Delete "$PLUGINSDIR\app.7z"
  ; 核对文件个数：磁盘满了、被杀毒软件拦下时能及时发现
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  ${If} $1 < ${COUNT}
    MessageBox MB_OK|MB_ICONSTOP "没有装完整（应有 ${COUNT} 个文件，实际 $1 个）。可能是磁盘空间不够，或者杀毒软件拦下了一部分。请处理后重新安装。" /SD IDOK
    SetErrorLevel 4
    Quit
  ${EndIf}
  WriteUninstaller "$INSTDIR\uninstall.exe"
  CreateShortCut "$DESKTOP\${NAME}.lnk" "$INSTDIR\${EXE}.exe"
  CreateShortCut "$SMPROGRAMS\${NAME}.lnk" "$INSTDIR\${EXE}.exe"
  WriteRegStr HKCU "Software\${EXE}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNKEY}" "DisplayName" "${NAME}"
  WriteRegStr HKCU "${UNKEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNKEY}" "Publisher" "${NAME}"
  WriteRegStr HKCU "${UNKEY}" "DisplayIcon" "$INSTDIR\${EXE}.exe"
  WriteRegStr HKCU "${UNKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNKEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNKEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNKEY}" "EstimatedSize" ${SIZE}
  WriteRegDWORD HKCU "${UNKEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNKEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Call un.closed
  SetOutPath "$INSTDIR\resources\sim"
  nsExec::Exec '"$INSTDIR\resources\python\python.exe" -c "from sim import config; config.drop_links()"'
  Pop $0
  SetOutPath "$TEMP"
  !insertmacro wipe
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"                                                     ; 里面还有别的文件时不删
  Delete "$DESKTOP\${NAME}.lnk"
  Delete "$SMPROGRAMS\${NAME}.lnk"
  RMDir /r "$APPDATA\${NAME}"                                          ; 窗口位置和界面缓存。项目和设置在用户文件夹里，不动
  DeleteRegKey HKCU "${UNKEY}"
  DeleteRegKey HKCU "Software\${EXE}"
  MessageBox MB_OK|MB_ICONINFORMATION "已经卸载。你的项目文件夹没有动：$PROFILE\${NAME}" /SD IDOK
SectionEnd
