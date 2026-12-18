# Deletes everything azure_deploy.ps1 made, so nothing can keep costing money.
# Run it from the repo folder:  .\deploy\azure_teardown.ps1

$ErrorActionPreference = "Continue"  # az warnings on stderr are not failures; exit codes are checked
$Group = "rg-ai-trading-arena"

$SubId = (az account show --query id -o tsv)
if ($LASTEXITCODE -ne 0) { throw "Not signed in. Run: az login" }
$Vault = "kv-arena-" + $SubId.Substring(0, 8)

Write-Host "Deleting resource group $Group and everything in it (takes a few minutes)..."
az group delete --name $Group --yes
if ($LASTEXITCODE -ne 0) { throw "Could not delete $Group" }

# A deleted Key Vault is kept for 90 days in case it was a mistake (free while
# deleted). Purging removes it for good, so the same name can be used again.
Write-Host "Purging the deleted Key Vault $Vault..."
az keyvault purge --name $Vault 2>$null

Write-Host "Done. Check the portal: Resource groups should no longer list $Group."
