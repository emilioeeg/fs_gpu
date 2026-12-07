$ErrorActionPreference = "Stop"

# ------------------------------------------------------------
# pstart - Project Launcher
# Contract Loader + Validator + Dynamic Menu + Action Execution
# ------------------------------------------------------------

function Fail {
    param(
        [string]$Message
    )

    Write-Host ""
    Write-Host "ERROR: $Message" -ForegroundColor Red
    Write-Host ""
    exit 1
}

function Pause-Menu {
    Write-Host ""
    Read-Host "Press ENTER to continue"
}

function Invoke-ProjectCommand {
    param(
        [Parameter(Mandatory)]
        [string]$Command
    )

    Write-Host ""
    Write-Host "----------------------------------------" -ForegroundColor DarkGray
    Write-Host "Executing:" -ForegroundColor Yellow
    Write-Host "  $Command"
    Write-Host "----------------------------------------" -ForegroundColor DarkGray
    Write-Host ""

    Push-Location $ProjectRoot

    try {
        # Execute the command in the current PowerShell session.

        Invoke-Expression $Command

        if ($null -ne $LASTEXITCODE) {
            $ExitCode = $LASTEXITCODE
        }
        else {
            $ExitCode = 0
        }
    }
    catch {
        Write-Host ""
        Write-Host "Execution error:" -ForegroundColor Red
        Write-Host $_.Exception.Message
        $ExitCode = 1
    }
    finally {
        Pop-Location
    }

    Write-Host ""

    if ($ExitCode -eq 0) {
        Write-Host "Command completed successfully." -ForegroundColor Green
    }
    else {
        Write-Host "Command failed with exit code $ExitCode." -ForegroundColor Red
    }

    return $ExitCode
}
function Invoke-ProjectAction {
    param(
        [Parameter(Mandatory)]
        [hashtable]$Action
    )

    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host " $($Action.Name)" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan

    if ($Action.ContainsKey("Description")) {
        Write-Host ""
        Write-Host $Action.Description
    }

    # --------------------------------------------------------
    # Single command
    # --------------------------------------------------------

    if ($Action.ContainsKey("Command")) {

        $ExitCode = Invoke-ProjectCommand `
            -Command ([string]$Action.Command)

        return $ExitCode
    }

    # --------------------------------------------------------
    # Multiple sequential steps
    # --------------------------------------------------------

    if ($Action.ContainsKey("Steps")) {

        $Steps = @($Action.Steps)

        Write-Host ""
        Write-Host "Executing $($Steps.Count) step(s)." -ForegroundColor Yellow
        Write-Host ""

        for ($i = 0; $i -lt $Steps.Count; $i++) {

            $StepNumber = $i + 1
            $Step = [string]$Steps[$i]

            Write-Host ""
            Write-Host "STEP $StepNumber / $($Steps.Count)" -ForegroundColor Cyan

            $ExitCode = Invoke-ProjectCommand -Command $Step

            if ($ExitCode -ne 0) {
                Write-Host ""
                Write-Host "Execution stopped because step $StepNumber failed." -ForegroundColor Red
                return $ExitCode
            }
        }

        Write-Host ""
        Write-Host "All steps completed successfully." -ForegroundColor Green

        return 0
    }

    return 0
}

# ------------------------------------------------------------
# 1. Resolve project root
# ------------------------------------------------------------

$ProjectRoot = $PSScriptRoot

if (-not $ProjectRoot) {
    Fail "Could not determine project root."
}

$ContractPath = Join-Path $ProjectRoot ".project\local.ps1"

if (-not (Test-Path $ContractPath -PathType Leaf)) {
    Fail "Project contract not found: $ContractPath"
}

# ------------------------------------------------------------
# 2. Load contract
# ------------------------------------------------------------

try {
    $ContractOutput = @(& $ContractPath)
}
catch {
    Fail "The project contract could not be loaded.`n$($_.Exception.Message)"
}

if ($ContractOutput.Count -ne 1) {
    Fail "The project contract must return exactly one object."
}

$Project = $ContractOutput[0]

# ------------------------------------------------------------
# 3. Validate root structure
# ------------------------------------------------------------

if ($null -eq $Project) {
    Fail "The project contract returned no object."
}

if ($Project -isnot [hashtable]) {
    Fail "The project contract must return a hashtable."
}

if (-not $Project.ContainsKey("Project")) {
    Fail "Missing required section: Project"
}

if (-not $Project.ContainsKey("Actions")) {
    Fail "Missing required section: Actions"
}

# ------------------------------------------------------------
# 4. Validate Project
# ------------------------------------------------------------

if ($Project.Project -isnot [hashtable]) {
    Fail "Project must be a hashtable."
}

if (-not $Project.Project.ContainsKey("Name")) {
    Fail "Missing required property: Project.Name"
}

if ([string]::IsNullOrWhiteSpace([string]$Project.Project.Name)) {
    Fail "Project.Name cannot be empty."
}

# ------------------------------------------------------------
# 5. Validate Actions
# ------------------------------------------------------------

if ($Project.Actions -isnot [array]) {
    Fail "Actions must be an array."
}

$ActionNames = @()

foreach ($Action in $Project.Actions) {

    if ($Action -isnot [hashtable]) {
        Fail "Each action must be a hashtable."
    }

    if (-not $Action.ContainsKey("Name")) {
        Fail "An action is missing required property: Name"
    }

    if ([string]::IsNullOrWhiteSpace([string]$Action.Name)) {
        Fail "Action.Name cannot be empty."
    }

    if ($ActionNames -contains $Action.Name) {
        Fail "Duplicate action name: $($Action.Name)"
    }

    $ActionNames += $Action.Name

    $HasCommand = $Action.ContainsKey("Command")
    $HasSteps   = $Action.ContainsKey("Steps")

    if ($HasCommand -and $HasSteps) {
        Fail "Action '$($Action.Name)' cannot define both Command and Steps."
    }

    if (-not $HasCommand -and -not $HasSteps) {
        Fail "Action '$($Action.Name)' must define Command or Steps."
    }

    if ($HasCommand) {
        if ([string]::IsNullOrWhiteSpace([string]$Action.Command)) {
            Fail "Action '$($Action.Name)' has an empty Command."
        }
    }

    if ($HasSteps) {

        if ($Action.Steps -isnot [array]) {
            Fail "Action '$($Action.Name)'.Steps must be an array."
        }

        if ($Action.Steps.Count -eq 0) {
            Fail "Action '$($Action.Name)'.Steps cannot be empty."
        }

        foreach ($Step in $Action.Steps) {
            if ([string]::IsNullOrWhiteSpace([string]$Step)) {
                Fail "Action '$($Action.Name)' contains an empty step."
            }
        }
    }
}

# ------------------------------------------------------------
# 6. Build dynamic menu
# ------------------------------------------------------------

$MenuItems = @()

foreach ($Action in $Project.Actions) {
    $MenuItems += @{
        Type   = "Action"
        Label  = $Action.Name
        Target = $Action
    }
}

if ($Project.ContainsKey("Guide")) {
    $MenuItems += @{
        Type   = "Guide"
        Label  = "Guide"
        Target = $Project.Guide
    }
}

if ($Project.ContainsKey("Configuration")) {
    $MenuItems += @{
        Type   = "Configuration"
        Label  = "Configuration"
        Target = $Project.Configuration
    }
}

# ------------------------------------------------------------
# 7. Main menu
# ------------------------------------------------------------

while ($true) {

    Clear-Host

    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host " pstart - Project Launcher" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""

    Write-Host $Project.Project.Name -ForegroundColor Yellow

    if ($Project.Project.ContainsKey("Description")) {
        Write-Host $Project.Project.Description
    }

    Write-Host ""
    Write-Host "----------------------------------------" -ForegroundColor DarkGray

    for ($i = 0; $i -lt $MenuItems.Count; $i++) {
        $Number = $i + 1
        Write-Host "[$Number] $($MenuItems[$i].Label)"
    }

    Write-Host "[Q] Exit"
    Write-Host ""

    $Selection = Read-Host "Select an option"

    if ($Selection -eq "Q" -or $Selection -eq "q") {
        Clear-Host
        exit 0
    }

    if ($Selection -notmatch '^\d+$') {
        Write-Host ""
        Write-Host "Invalid selection." -ForegroundColor Red
        Pause-Menu
        continue
    }

    $Index = [int]$Selection - 1

    if ($Index -lt 0 -or $Index -ge $MenuItems.Count) {
        Write-Host ""
        Write-Host "Invalid selection." -ForegroundColor Red
        Pause-Menu
        continue
    }

    $Selected = $MenuItems[$Index]

    Clear-Host

    switch ($Selected.Type) {

        # ----------------------------------------------------
        # ACTION
        # ----------------------------------------------------

        "Action" {

            $ExitCode = Invoke-ProjectAction `
                -Action $Selected.Target

            Write-Host ""

            if ($ExitCode -eq 0) {
                Write-Host "Action completed successfully." -ForegroundColor Green
            }
            else {
                Write-Host "Action failed." -ForegroundColor Red
            }

            Pause-Menu
        }

        # ----------------------------------------------------
        # GUIDE
        # ----------------------------------------------------

        "Guide" {

            $Guide = $Selected.Target

            Write-Host "========================================" -ForegroundColor Cyan
            Write-Host " Guide" -ForegroundColor Cyan
            Write-Host "========================================" -ForegroundColor Cyan
            Write-Host ""

            if ($Guide.ContainsKey("Summary")) {
                Write-Host "Summary" -ForegroundColor Yellow
                Write-Host $Guide.Summary
                Write-Host ""
            }

            if ($Guide.ContainsKey("Prerequisites")) {
                Write-Host "Prerequisites" -ForegroundColor Yellow

                foreach ($Item in $Guide.Prerequisites) {
                    Write-Host "  - $Item"
                }

                Write-Host ""
            }

            if ($Guide.ContainsKey("Usage")) {
                Write-Host "Usage" -ForegroundColor Yellow

                foreach ($Item in $Guide.Usage) {
                    Write-Host "  - $Item"
                }

                Write-Host ""
            }

            if ($Guide.ContainsKey("Notes")) {
                Write-Host "Notes" -ForegroundColor Yellow

                foreach ($Item in $Guide.Notes) {
                    Write-Host "  - $Item"
                }
            }

            Pause-Menu
        }

        # ----------------------------------------------------
        # CONFIGURATION
        # ----------------------------------------------------

        "Configuration" {

            $Configuration = $Selected.Target

            Write-Host "========================================" -ForegroundColor Cyan
            Write-Host " Configuration" -ForegroundColor Cyan
            Write-Host "========================================" -ForegroundColor Cyan
            Write-Host ""

            if ($Configuration.ContainsKey("File")) {
                Write-Host "File:" -ForegroundColor Yellow
                Write-Host "  $($Configuration.File)"
            }
            else {
                Write-Host "File:" -ForegroundColor Yellow
                Write-Host "  .project\local.ps1"
            }

            Pause-Menu
        }
    }
}