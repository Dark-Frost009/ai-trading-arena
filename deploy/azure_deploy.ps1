# Puts the dashboard on Azure Container Apps, with a Key Vault for secrets.
#
# Before you run it:
#   1. Set a budget alert in the Azure portal (Cost Management > Budgets, Rs 800/month).
#   2. Install the Azure CLI and sign in:  az login
#   3. The image must be on ghcr.io (CI publishes it on every push to main).
#
# Run it from the repo folder:   .\deploy\azure_deploy.ps1
# Delete everything again with:  .\deploy\azure_teardown.ps1
#
# Why it should cost about nothing:
#   - Container Apps "Consumption" plan with min replicas = 0: when nobody visits,
#     nothing runs. The monthly free grant (180,000 vCPU-seconds, 2 million
#     requests) is far more than a portfolio site uses.
#   - Logs are switched off (--logs-destination none), so there is no Log
#     Analytics workspace charging per GB.
#   - The image lives on GitHub's free registry, not a paid Azure registry.
#   - Key Vault Standard charges per 10,000 reads, a fraction of a rupee here.

$ErrorActionPreference = "Stop"

$Location = "centralindia"
$Group    = "rg-ai-trading-arena"
$Env      = "cae-ai-trading-arena"
$App      = "ai-trading-arena"
$Image    = "ghcr.io/dark-frost009/ai-trading-arena:latest"

function Invoke-Az {
    # Run one az command and stop the script if it fails. az prints harmless
    # warnings on stderr, which Windows PowerShell 5.1 would treat as errors,
    # so judge success by the exit code instead.
    $ErrorActionPreference = "Continue"
    az @args
    if ($LASTEXITCODE -ne 0) { throw "az $($args -join ' ') failed" }
}

Write-Host "Signed in as:"
Invoke-Az account show --query "{subscription:name, user:user.name}" -o table

# Key Vault names must be unique across all of Azure, so add a short code made
# from the subscription id (the same code every time you run this).
$SubId = (az account show --query id -o tsv)
$Vault = "kv-arena-" + $SubId.Substring(0, 8)

Write-Host "`n1/6 Turning on the Azure services we use (only needed once)"
Invoke-Az provider register --namespace Microsoft.App --wait
Invoke-Az provider register --namespace Microsoft.KeyVault --wait

Write-Host "`n2/6 Resource group (a folder that holds everything, easy to delete)"
Invoke-Az group create --name $Group --location $Location -o none

Write-Host "`n3/6 Container Apps environment, with logs off to avoid log charges"
Invoke-Az containerapp env create --name $Env --resource-group $Group `
    --location $Location --logs-destination none -o none

Write-Host "`n4/6 The app itself: scale 0 to 1 copies, public HTTPS address"
Invoke-Az containerapp create --name $App --resource-group $Group `
    --environment $Env --image $Image --target-port 8000 --ingress external `
    --min-replicas 0 --max-replicas 1 --cpu 0.25 --memory 0.5Gi `
    --system-assigned -o none

Write-Host "`n5/6 Key Vault, and permission for the app (only the app) to read its secrets"
Invoke-Az keyvault create --name $Vault --resource-group $Group --location $Location `
    --enable-rbac-authorization true -o none
$VaultId  = (az keyvault show --name $Vault --query id -o tsv)
$AppIdent = (az containerapp show --name $App --resource-group $Group --query identity.principalId -o tsv)
Invoke-Az role assignment create --assignee-object-id $AppIdent --assignee-principal-type ServicePrincipal `
    --role "Key Vault Secrets User" --scope $VaultId -o none

# You also need permission to write the secret yourself.
$Me = (az ad signed-in-user show --query id -o tsv)
Invoke-Az role assignment create --assignee-object-id $Me --assignee-principal-type User `
    --role "Key Vault Secrets Officer" --scope $VaultId -o none

Write-Host "`n6/6 The secret, linked into the app as an environment variable"
# The deployed dashboard is read-only and calls no model, so it needs no real key.
# A placeholder is stored to prove the path works: Key Vault -> managed identity ->
# app setting, with no secret in the code, in GitHub or in this script.
# To store a real key later, type it into the Azure portal, not into a file.
$exists = az keyvault secret list --vault-name $Vault --query "[?name=='anthropic-api-key'] | length(@)" -o tsv
if ($exists -ne "1") {
    Write-Host "Waiting 30 s for the new permission to reach Key Vault..."
    Start-Sleep -Seconds 30
    Invoke-Az keyvault secret set --vault-name $Vault --name anthropic-api-key --value "not-set" -o none
}
$SecretUri = "https://$Vault.vault.azure.net/secrets/anthropic-api-key"
Invoke-Az containerapp secret set --name $App --resource-group $Group `
    --secrets "anthropic-api-key=keyvaultref:$SecretUri,identityref:system" -o none
Invoke-Az containerapp update --name $App --resource-group $Group `
    --set-env-vars "ANTHROPIC_API_KEY=secretref:anthropic-api-key" -o none

$Url = az containerapp show --name $App --resource-group $Group --query properties.configuration.ingress.fqdn -o tsv
Write-Host "`nDone. The dashboard is at: https://$Url"
Write-Host "The first visit after a quiet spell takes a few seconds while a copy starts up."
