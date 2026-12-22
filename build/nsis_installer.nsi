; NSIS Modern UI 2 installer script for Ayris (Windows x64)
Unicode true

!include "MUI2.nsh"
!include "Sections.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"

!ifndef APP_NAME
  !define APP_NAME "Ayris"
!endif
!ifndef APP_VERSION
  !define APP_VERSION "0.1.1"
!endif
!ifndef PRODUCT_VERSION
  !define PRODUCT_VERSION "0.1.1.0"
!endif
!ifndef COMPANY
  !define COMPANY "Ayris contributors"
!endif
!ifndef COPYRIGHT
  !define COPYRIGHT "© 2026 Ayris contributors"
!endif
!ifndef DESCRIPTION
  !define DESCRIPTION "Ayris — голосовой помощник для Windows"
!endif
!ifndef DIST_DIR
  !error "DIST_DIR must be defined"
!endif
!ifndef OUT_FILE
  !error "OUT_FILE must be defined"
!endif
!ifndef ICON_FILE
  !error "ICON_FILE must be defined"
!endif
!ifndef LICENSE_FILE
  !error "LICENSE_FILE must be defined"
!endif
!ifndef ESTIMATED_SIZE_KB
  !define ESTIMATED_SIZE_KB "1048576"
!endif

!define UNINST_REG_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Ayris"
!define AUTOSTART_REG_KEY "Software\Microsoft\Windows\CurrentVersion\Run"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "${OUT_FILE}"
InstallDir "$PROGRAMFILES64\Ayris"
InstallDirRegKey HKLM "${UNINST_REG_KEY}" "InstallLocation"
RequestExecutionLevel admin

SetCompressor /SOLID lzma
SetCompressorDictSize 64

ShowInstDetails show
ShowUninstDetails show

VIProductVersion "${PRODUCT_VERSION}"
VIAddVersionKey "ProductName" "${APP_NAME}"
VIAddVersionKey "CompanyName" "${COMPANY}"
VIAddVersionKey "FileDescription" "Установщик ${APP_NAME} ${APP_VERSION}"
VIAddVersionKey "FileVersion" "${PRODUCT_VERSION}"
VIAddVersionKey "ProductVersion" "${APP_VERSION}"
VIAddVersionKey "LegalCopyright" "${COPYRIGHT}"
VIAddVersionKey "OriginalFilename" "Ayris-Setup-${APP_VERSION}.exe"

!define MUI_ABORTWARNING
!define MUI_ICON "${ICON_FILE}"
!define MUI_UNICON "${ICON_FILE}"
!define MUI_COMPONENTSPAGE_SMALLDESC

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${LICENSE_FILE}"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES

!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Запустить ${APP_NAME}"
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchAyris
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Russian"

LangString DESC_SecCore ${LANG_RUSSIAN} "Основные файлы ${APP_NAME}, все движки (STT/TTS/WakeWord/LLM), интерфейсы и базовые офлайн-модели речи."
LangString DESC_SecDesktop ${LANG_RUSSIAN} "Создать ярлык ${APP_NAME} на рабочем столе."
LangString DESC_SecAutostart ${LANG_RUSSIAN} "Автоматически запускать ${APP_NAME} в свёрнутом виде при входе в Windows."

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "${APP_NAME} поддерживает только 64-разрядную Windows (x64)."
    Abort
  ${EndIf}
  SetRegView 64
FunctionEnd

Function un.onInit
  SetRegView 64
FunctionEnd

Function LaunchAyris
  Exec '"$WINDIR\explorer.exe" "$INSTDIR\ayris.exe"'
FunctionEnd

!macro StopRunningAyris
  nsExec::ExecToStack 'taskkill /IM ayris.exe'
  Pop $0
  Pop $1
  ${If} $0 == 0
    Sleep 1500
  ${EndIf}
  nsExec::ExecToStack 'taskkill /F /T /IM ayris.exe'
  Pop $0
  Pop $1
!macroend

Section "!${APP_NAME} (обязательно)" SecCore
  SectionIn RO
  !insertmacro StopRunningAyris

  ; При обновлении поверх старой версии очищаем старые каталоги приложения,
  ; чтобы от прошлых релизов не оставались устаревшие DLL/PYD и ресурсы.
  ; Пользовательский профиль (%APPDATA%\Ayris / AYRIS_PROFILE) не затрагивается.
  IfFileExists "$INSTDIR\ayris.exe" 0 +5
    RMDir /r "$INSTDIR\_internal"
    RMDir /r "$INSTDIR\resources"
    RMDir /r "$INSTDIR\design"
    RMDir /r "$INSTDIR\models"

  SetOutPath "$INSTDIR"
  File /r "${DIST_DIR}\*.*"

  ; Start Menu shortcuts
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\ayris.exe" "" "$INSTDIR\resources\icons\ayris.ico" 0
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\Удалить ${APP_NAME}.lnk" "$INSTDIR\uninstall.exe" "" "$INSTDIR\resources\icons\ayris.ico" 0

  ; Protocol ayris://
  WriteRegStr HKLM "Software\Classes\ayris" "" "URL:Ayris Protocol"
  WriteRegStr HKLM "Software\Classes\ayris" "URL Protocol" ""
  WriteRegStr HKLM "Software\Classes\ayris\DefaultIcon" "" "$INSTDIR\ayris.exe,0"
  WriteRegStr HKLM "Software\Classes\ayris\shell\open\command" "" '"$INSTDIR\ayris.exe" "%1"'

  ; Uninstaller and Add/Remove Programs metadata
  WriteUninstaller "$INSTDIR\uninstall.exe"
  WriteRegStr HKLM "${UNINST_REG_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKLM "${UNINST_REG_KEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKLM "${UNINST_REG_KEY}" "Publisher" "${COMPANY}"
  WriteRegStr HKLM "${UNINST_REG_KEY}" "DisplayIcon" "$INSTDIR\ayris.exe,0"
  WriteRegStr HKLM "${UNINST_REG_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKLM "${UNINST_REG_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKLM "${UNINST_REG_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKLM "${UNINST_REG_KEY}" "EstimatedSize" ${ESTIMATED_SIZE_KB}
  WriteRegDWORD HKLM "${UNINST_REG_KEY}" "NoModify" 1
  WriteRegDWORD HKLM "${UNINST_REG_KEY}" "NoRepair" 1
SectionEnd

Section "Ярлык на рабочем столе" SecDesktop
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\ayris.exe" "" "$INSTDIR\resources\icons\ayris.ico" 0
SectionEnd

Section /o "Автозапуск с Windows" SecAutostart
  WriteRegStr HKCU "${AUTOSTART_REG_KEY}" "${APP_NAME}" '"$INSTDIR\ayris.exe" --minimized'
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} $(DESC_SecCore)
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} $(DESC_SecDesktop)
  !insertmacro MUI_DESCRIPTION_TEXT ${SecAutostart} $(DESC_SecAutostart)
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  !insertmacro StopRunningAyris

  Delete "$DESKTOP\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\Удалить ${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"

  DeleteRegValue HKCU "${AUTOSTART_REG_KEY}" "${APP_NAME}"
  DeleteRegKey HKLM "Software\Classes\ayris"
  DeleteRegKey HKLM "${UNINST_REG_KEY}"

  RMDir /r "$INSTDIR"

  IfSilent +4
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Удалить пользовательские данные ${APP_NAME} (профиль, команды, настройки, модели и логи в %APPDATA%\Ayris)?$\r$\n$\r$\nВыберите «Нет» (рекомендуется), чтобы сохранить данные." IDNO +2
    RMDir /r "$APPDATA\Ayris"
SectionEnd
