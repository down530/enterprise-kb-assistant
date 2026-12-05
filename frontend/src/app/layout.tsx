import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "中文阅读理解 RAG 研究",
  description: "基础 RAG 与双层反思 RAG 的可复现实验",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
