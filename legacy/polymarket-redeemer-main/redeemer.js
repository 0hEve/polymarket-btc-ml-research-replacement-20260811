import { RelayClient, RelayerTxType } from "@polymarket/builder-relayer-client";
import { BuilderConfig } from "@polymarket/builder-signing-sdk";
import { createWalletClient, http, getAddress } from "viem";
import { privateKeyToAccount } from "viem/accounts";
import { polygon } from "viem/chains";
import { Interface, ZeroHash } from "ethers";

// ─── Configuration ──────────────────────────────────────────────────────────
const PRIVATE_KEY = process.env.PRIVATE_KEY;
const PROXY_ADDRESS = process.env.PROXY_ADDRESS;

if (!PRIVATE_KEY || !PROXY_ADDRESS) {
    throw new Error("PRIVATE_KEY and PROXY_ADDRESS must be set in the environment.");
}

const builderConfig = new BuilderConfig({
    localBuilderCreds: {
        key: process.env.POLY_BUILDER_API_KEY,
        secret: process.env.POLY_BUILDER_SECRET,
        passphrase: process.env.POLY_BUILDER_PASSPHRASE,
    },
});

const POLYGON_CHAIN_ID = 137;
const RELAYER_URL = "https://relayer-v2.polymarket.com";
const CTF_ADDRESS = getAddress("0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"); // Conditional Tokens Framework
const USDC_E_ADDRESS = getAddress("0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174");

// ─── Setup ──────────────────────────────────────────────────────────────────
const account = privateKeyToAccount(
    typeof PRIVATE_KEY === "string" && PRIVATE_KEY.startsWith("0x")
        ? PRIVATE_KEY
        : `0x${PRIVATE_KEY}`
);
const wallet = createWalletClient({
    account,
    chain: polygon,
    transport: http(),
});

// Initialize the Relayer Client. We use 'SAFE' because standard browser crypto
// wallets linked to Polymarket use Gnosis Safe proxies.
const relayClient = new RelayClient(
    RELAYER_URL,
    POLYGON_CHAIN_ID,
    wallet,
    builderConfig,
    RelayerTxType.SAFE
);

function toBytes32(hex) {
    if (!hex || typeof hex !== "string") return null;
    const raw = hex.startsWith("0x") ? hex.slice(2) : hex;
    if (raw.length > 64) return `0x${raw.slice(-64)}`;
    return `0x${raw.padStart(64, "0")}`;
}

// ─── Main Claim Logic ───────────────────────────────────────────────────────
async function runClaimCheck() {
    console.log(`\n[${new Date().toISOString()}] Checking claimable positions for ${PROXY_ADDRESS}...`);

    try {
        // 1. Fetch redeemable positions from Polymarket Data API
        const res = await fetch(
            `https://data-api.polymarket.com/positions?user=${PROXY_ADDRESS}&redeemable=true`
        );
        const raw = await res.json();

        const data = Array.isArray(raw) ? raw : raw?.data ?? raw?.positions ?? [];
        if (!Array.isArray(data) || data.length === 0) {
            console.log("[INFO] No claimable positions found at this time.");
            return;
        }

        const claimable = data.filter((pos) => pos.redeemable === true);
        if (claimable.length === 0) {
            console.log("[INFO] No claimable positions found at this time.");
            return;
        }

        console.log(`[INFO] Found ${claimable.length} markets to claim. Preparing gasless transaction...`);

        // 2. Prepare the smart contract call data
        const ctfAbi = [
            "function redeemPositions(address collateralToken, bytes32 parentCollectionId, bytes32 conditionId, uint256[] indexSets)",
        ];
        const iface = new Interface(ctfAbi);

        const transactions = [];
        for (const pos of claimable) {
            const conditionId = toBytes32(pos.conditionId);
            if (!conditionId) {
                console.warn("[WARN] Skipping position with missing/invalid conditionId:", pos.conditionId);
                continue;
            }
            transactions.push({
                to: CTF_ADDRESS,
                data: iface.encodeFunctionData("redeemPositions", [
                    USDC_E_ADDRESS,
                    ZeroHash,
                    conditionId,
                    [1, 2],
                ]),
                value: "0",
            });
        }

        if (transactions.length === 0) {
            console.log("[WARN] No valid transactions to submit.");
            return;
        }

        // 3. Submit to the Relayer
        console.log("[INFO] Signing with wallet and sending to Relayer...");
        const response = await relayClient.execute(transactions, "Claim Winnings");

        const hash = response.transactionHash ?? response.hash;
        console.log(`[SUCCESS] Gasless transaction submitted! Hash: ${hash ?? "Check Polygonscan"}`);
    } catch (error) {
        console.error("[ERROR] Claim failed:", error?.message ?? error);
    }
}

// ─── Scheduler ──────────────────────────────────────────────────────────────
const INTERVAL_MS = 10 * 60 * 1000; // 10 minutes

function scheduleNextCheck() {
    console.log(`[INFO] Next check in 10 min`);
    setTimeout(async () => {
        await runClaimCheck();
        scheduleNextCheck();
    }, INTERVAL_MS);
}

// ─── Entry Point ────────────────────────────────────────────────────────────
async function main() {
    console.log("======================================================");
    console.log(" Polymarket Auto-Claimer (Gasless Relayer Client)");
    console.log(" Checking every 10 minutes");
    console.log("======================================================\n");

    if (!PRIVATE_KEY || !PROXY_ADDRESS) {
        console.error("[ERROR] PRIVATE_KEY and PROXY_ADDRESS must be set in the environment.");
        process.exit(1);
    }

    await runClaimCheck();
    scheduleNextCheck();
}

main().catch(console.error);
