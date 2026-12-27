import { Pool } from "pg";
import dotenv from "dotenv";
dotenv.config();

const pool = new Pool({
  connectionString: process.env.DATABASE_URL,
});

// Check the connection once, then hand the client back to the pool. Keeping it
// checked out stops pool.end() from finishing, so sync scripts never exit.
pool.connect()
  .then((client) => {
    console.log("✅ PostgreSQL connected");
    client.release();
  })
  .catch((err) => console.error("❌ DB error:", err));

export default pool;